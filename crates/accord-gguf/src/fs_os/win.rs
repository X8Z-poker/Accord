//! Windows Win32 handle-based OS primitives for `fs_safety`.
//!
//! - **Inputs**: Directory/file paths, open [`File`] handles, and bare leaf target names.
//! - **Outputs**: Win32 directory handles, exclusive part handles, 128-bit/64-bit file
//!   identities, delete-on-close disposition marking, and handle-based atomic renames.
//! - **Invariants**: Compiled only on `#[cfg(windows)]` via `fs_os/mod.rs`; uses direct
//!   `kernel32` FFI with `#[repr(C)]` layouts and zero external crate dependencies.

use crate::fs_safety::FileIdentity;
use std::fs::File;
use std::io;
use std::path::Path;

pub(crate) fn open_dir_handle(dir: &Path) -> io::Result<File> {
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)
}

pub(crate) fn open_exclusive_part_handle(path: &Path) -> io::Result<File> {
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const DELETE_RIGHT: u32 = 0x0001_0000;
    OpenOptions::new()
        .access_mode(GENERIC_READ | GENERIC_WRITE | DELETE_RIGHT)
        .create_new(true)
        .open(path)
}

pub(crate) fn file_identity_from_open_file(file: &File) -> io::Result<FileIdentity> {
    use std::os::windows::io::AsRawHandle;

    const FILE_ID_INFO_CLASS: u32 = 18;

    #[repr(C)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        dw_file_attributes: u32,
        ft_creation_time: FileTime,
        ft_last_access_time: FileTime,
        ft_last_write_time: FileTime,
        dw_volume_serial_number: u32,
        n_file_size_high: u32,
        n_file_size_low: u32,
        n_number_of_links: u32,
        n_file_index_high: u32,
        n_file_index_low: u32,
    }

    #[repr(C)]
    struct FileIdInfo {
        volume_serial_number: u64,
        file_id: [u8; 16],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;

        fn GetFileInformationByHandleEx(
            h_file: *mut core::ffi::c_void,
            file_information_class: u32,
            lp_file_information: *mut core::ffi::c_void,
            dw_buffer_size: u32,
        ) -> i32;
    }

    let handle = file.as_raw_handle();
    let mut id_info = FileIdInfo {
        volume_serial_number: 0,
        file_id: [0u8; 16],
    };
    let ok_ex = unsafe {
        GetFileInformationByHandleEx(
            handle,
            FILE_ID_INFO_CLASS,
            (&mut id_info as *mut FileIdInfo).cast::<core::ffi::c_void>(),
            core::mem::size_of::<FileIdInfo>() as u32,
        )
    };
    if ok_ex != 0 {
        return Ok(FileIdentity::Win128 {
            volume_serial: id_info.volume_serial_number,
            file_id: id_info.file_id,
        });
    }

    let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    let ok = unsafe { GetFileInformationByHandle(handle, info.as_mut_ptr()) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let info = unsafe { info.assume_init() };
    let file_index = ((info.n_file_index_high as u64) << 32) | (info.n_file_index_low as u64);
    Ok(FileIdentity::Win64 {
        volume_serial: info.dw_volume_serial_number,
        file_index,
    })
}

pub(crate) fn file_identity_os(path: &Path) -> io::Result<FileIdentity> {
    let file = open_dir_handle(path)?;
    file_identity_from_open_file(&file)
}

pub(crate) fn file_identity_os_nofollow(path: &Path) -> io::Result<Option<FileIdentity>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Ok(None);
            }
            Ok(Some(file_identity_os(path)?))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub(crate) fn win_mark_handle_delete_on_close(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;

    const FILE_DISPOSITION_INFO_CLASS: u32 = 4;

    #[repr(C)]
    struct FileDispositionInfo {
        delete_file: u8,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            file_information_class: u32,
            lp_file_information: *const core::ffi::c_void,
            dw_buffer_size: u32,
        ) -> i32;
    }

    let info = FileDispositionInfo { delete_file: 1 };
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FILE_DISPOSITION_INFO_CLASS,
            (&info as *const FileDispositionInfo).cast::<core::ffi::c_void>(),
            core::mem::size_of::<FileDispositionInfo>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Renames an ALREADY-OPEN file handle into the pinned `parent_handle` directory using
/// `GetFinalPathNameByHandleW(parent_handle)` + `SetFileInformationByHandle(FileRenameInfo)`
/// (`RootDirectory = NULL`, as required by Win32 user-mode `SetFileInformationByHandle`) with
/// target-ABI `#[repr(C)]` layout (`offset_of!`).
pub(crate) fn win_rename_open_handle_in_dir(
    file: &File,
    parent_handle: &File,
    dst_leaf: &str,
    overwrite: bool,
) -> io::Result<()> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;

    const FILE_RENAME_INFO_CLASS: u32 = 3;
    const FILE_NAME_NORMALIZED: u32 = 0x0;
    const ERROR_FILE_EXISTS: i32 = 80;
    const ERROR_ALREADY_EXISTS: i32 = 183;

    if dst_leaf.is_empty()
        || dst_leaf.contains('\\')
        || dst_leaf.contains('/')
        || dst_leaf.contains(':')
        || dst_leaf.contains('\0')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "destination rename target must be a bare leaf filename",
        ));
    }

    #[repr(C)]
    struct FileRenameInfoPrefix {
        replace_if_exists: u8,
        root_directory: *mut core::ffi::c_void,
        file_name_length: u32,
        file_name: [u16; 1],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFinalPathNameByHandleW(
            h_file: *mut core::ffi::c_void,
            lpsz_file_path: *mut u16,
            cch_file_path: u32,
            dw_flags: u32,
        ) -> u32;

        fn SetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            file_information_class: u32,
            lp_file_information: *const core::ffi::c_void,
            dw_buffer_size: u32,
        ) -> i32;
    }

    // Resolve the exact current kernel path of our already-open pinned `parent_handle`.
    let needed = unsafe {
        GetFinalPathNameByHandleW(
            parent_handle.as_raw_handle(),
            core::ptr::null_mut(),
            0,
            FILE_NAME_NORMALIZED,
        )
    };
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut dir_wide = vec![0u16; needed as usize];
    let written = unsafe {
        GetFinalPathNameByHandleW(
            parent_handle.as_raw_handle(),
            dir_wide.as_mut_ptr(),
            needed,
            FILE_NAME_NORMALIZED,
        )
    };
    if written == 0 || written >= needed {
        return Err(io::Error::last_os_error());
    }
    dir_wide.truncate(written as usize);

    // Strip any `\\?\` prefix if `SetFileInformationByHandle` prefers standard Win32 path,
    // or join `\` + `dst_leaf` cleanly (keeping verbatim prefix works on long paths too!).
    if dir_wide.last().copied() != Some(b'\\' as u16) {
        dir_wide.push(b'\\' as u16);
    }
    dir_wide.extend(OsStr::new(dst_leaf).encode_wide());

    let name_byte_len = u32::try_from(dir_wide.len().checked_mul(2).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "destination path too long")
    })?)
    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "destination path too long"))?;

    let name_offset = core::mem::offset_of!(FileRenameInfoPrefix, file_name);
    let min_size = core::mem::size_of::<FileRenameInfoPrefix>();
    let total_bytes = (name_offset + (dir_wide.len() + 1) * 2).max(min_size);

    let align_words = total_bytes.div_ceil(core::mem::size_of::<usize>());
    let mut aligned_buf = vec![0usize; align_words];
    let raw_ptr = aligned_buf.as_mut_ptr().cast::<u8>();
    unsafe {
        let prefix = raw_ptr.cast::<FileRenameInfoPrefix>();
        (*prefix).replace_if_exists = u8::from(overwrite);
        (*prefix).root_directory = core::ptr::null_mut();
        (*prefix).file_name_length = name_byte_len;
        let dst_u16 = raw_ptr.add(name_offset).cast::<u16>();
        core::ptr::copy_nonoverlapping(dir_wide.as_ptr(), dst_u16, dir_wide.len());
        *dst_u16.add(dir_wide.len()) = 0;
    }

    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FILE_RENAME_INFO_CLASS,
            raw_ptr.cast::<core::ffi::c_void>(),
            u32::try_from(total_bytes)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "buffer too large"))?,
        )
    };
    if ok != 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    if matches!(err.raw_os_error(), Some(ERROR_FILE_EXISTS | ERROR_ALREADY_EXISTS)) {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, err));
    }
    Err(err)
}
