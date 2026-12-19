//! Windows `Local\` shared memory backing via `CreateFileMappingW` with an explicit
//! owner-only SDDL DACL (plus optional AppContainer SID) and `MapViewOfFile`.
//!
//! - **Inputs**: shared memory object name (`Local\<name>`) and non-zero byte length.
//! - **Outputs**: [`OsShmRegion`] owning the Win32 file-mapping handle and mapped base pointer.
//! - **Invariants**: `WinHandle` and `LocalMem` RAII guards release every handle/allocation on
//!   all exit paths, and `Drop` unmaps before closing to prevent leaks or double-free.

use std::ffi::c_void;
use std::io;
use std::mem::size_of;
use std::ptr::null_mut;

type BOOL = i32;
type DWORD = u32;
type HANDLE = *mut c_void;
type HLOCAL = *mut c_void;
type LPVOID = *mut c_void;
type LPCVOID = *const c_void;
type LPCWSTR = *const u16;
type LPWSTR = *mut u16;
type SIZE_T = usize;

const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;
const SDDL_REVISION_1: DWORD = 1;
const PAGE_READWRITE: DWORD = 0x04;
const FILE_MAP_WRITE: DWORD = 0x0002;
const FILE_MAP_READ: DWORD = 0x0004;
const FILE_MAP_RW: DWORD = FILE_MAP_READ | FILE_MAP_WRITE;
const ERROR_INSUFFICIENT_BUFFER: DWORD = 122;
const ERROR_ALREADY_EXISTS: DWORD = 183;
const TOKEN_QUERY: DWORD = 0x0008;
const TOKEN_USER_CLASS: u32 = 1;
const TOKEN_APP_CONTAINER_SID_CLASS: u32 = 31;

#[repr(C)]
struct SecurityAttributes {
    n_length: DWORD,
    lp_security_descriptor: LPVOID,
    b_inherit_handle: BOOL,
}

#[repr(C)]
struct SidAndAttributes {
    sid: *mut c_void,
    attributes: DWORD,
}

#[repr(C)]
struct TokenUser {
    user: SidAndAttributes,
}

#[repr(C)]
struct TokenAppContainerInformation {
    token_app_container: *mut c_void,
}

const _: () = assert!(std::mem::align_of::<TokenUser>() <= std::mem::align_of::<usize>());
const _: () = assert!(
    std::mem::align_of::<TokenAppContainerInformation>() <= std::mem::align_of::<usize>()
);

// SAFETY: Standard `kernel32.dll` Win32 file-mapping and handle-management symbols with
// matching `extern "system"` ABI signatures.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> DWORD;
    fn CloseHandle(h_object: HANDLE) -> BOOL;
    fn LocalFree(h_mem: HLOCAL) -> HLOCAL;
    fn GetCurrentProcess() -> HANDLE;
    fn CreateFileMappingW(
        h_file: HANDLE,
        lp_file_mapping_attributes: *const SecurityAttributes,
        fl_protect: DWORD,
        dw_maximum_size_high: DWORD,
        dw_maximum_size_low: DWORD,
        lp_name: LPCWSTR,
    ) -> HANDLE;
    fn OpenFileMappingW(
        dw_desired_access: DWORD,
        b_inherit_handle: BOOL,
        lp_name: LPCWSTR,
    ) -> HANDLE;
    fn MapViewOfFile(
        h_file_mapping_object: HANDLE,
        dw_desired_access: DWORD,
        dw_file_offset_high: DWORD,
        dw_file_offset_low: DWORD,
        dw_number_of_bytes_to_map: SIZE_T,
    ) -> LPVOID;
    fn UnmapViewOfFile(lp_base_address: LPCVOID) -> BOOL;
}

// SAFETY: Standard `advapi32.dll` Win32 token and SDDL security-descriptor symbols with
// matching `extern "system"` ABI signatures.
#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(
        process_handle: HANDLE,
        desired_access: DWORD,
        token_handle: *mut HANDLE,
    ) -> BOOL;
    fn GetTokenInformation(
        token_handle: HANDLE,
        token_information_class: u32,
        token_information: LPVOID,
        token_information_length: DWORD,
        return_length: *mut DWORD,
    ) -> BOOL;
    fn ConvertSidToStringSidW(sid: *mut c_void, string_sid: *mut LPWSTR) -> BOOL;
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        string_security_descriptor: LPCWSTR,
        string_sd_revision: DWORD,
        security_descriptor: *mut LPVOID,
        security_descriptor_size: *mut DWORD,
    ) -> BOOL;
}

struct WinHandle(HANDLE);

impl WinHandle {
    fn as_raw(&self) -> HANDLE {
        self.0
    }

    fn into_raw(mut self) -> HANDLE {
        let h = self.0;
        self.0 = null_mut();
        h
    }
}

impl Drop for WinHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid non-null Win32 handle owned exclusively by this guard.
            unsafe {
                let _ = CloseHandle(self.0);
            }
            self.0 = null_mut();
        }
    }
}

struct LocalMem(HLOCAL);

impl LocalMem {
    fn as_raw(&self) -> HLOCAL {
        self.0
    }
}

impl Drop for LocalMem {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a non-null `LocalAlloc` pointer returned by Win32 and owned
            // exclusively by this guard.
            unsafe {
                let _ = LocalFree(self.0);
            }
            self.0 = null_mut();
        }
    }
}

pub(crate) struct OsShmRegion {
    handle: HANDLE,
    ptr: *mut u8,
    _len: usize,
}

// SAFETY: `tok` must be a valid open process token handle with `TOKEN_QUERY` access, and `cls`
// must be `TOKEN_USER_CLASS` or `TOKEN_APP_CONTAINER_SID_CLASS`.
unsafe fn query_token_sid_string(tok: HANDLE, cls: u32) -> Option<String> {
    let mut needed: DWORD = 0;
    // SAFETY: `tok` is valid per caller contract; querying with null buffer and length 0 is
    // the documented Win32 pattern to obtain the required byte count in `needed`.
    unsafe {
        GetTokenInformation(tok, cls, null_mut(), 0, &mut needed);
        if GetLastError() != ERROR_INSUFFICIENT_BUFFER || needed == 0 {
            return None;
        }
    }
    let min_size = if cls == TOKEN_USER_CLASS {
        size_of::<TokenUser>()
    } else {
        size_of::<TokenAppContainerInformation>()
    };
    if (needed as usize) < min_size {
        return None;
    }
    // Pointer-aligned storage (usize alignment) so struct dereference is strictly aligned.
    let word_len = (needed as usize).div_ceil(size_of::<usize>());
    let cap_bytes_usize = word_len.checked_mul(size_of::<usize>())?;
    let cap_bytes = DWORD::try_from(cap_bytes_usize).ok()?;
    let mut aligned_buf = vec![0usize; word_len];
    let mut returned: DWORD = 0;

    // SAFETY: `aligned_buf` provides `cap_bytes` writable, `usize`-aligned bytes (meeting
    // compile-time checked alignment of `TokenUser`/`TokenAppContainerInformation`); on success
    // `returned >= min_size` guarantees the struct header is initialized before dereference,
    // and `LocalMem` frees the `ConvertSidToStringSidW` NUL-terminated UTF-16 buffer.
    unsafe {
        if GetTokenInformation(
            tok,
            cls,
            aligned_buf.as_mut_ptr() as LPVOID,
            cap_bytes,
            &mut returned,
        ) == 0
            || (returned as usize) < min_size
        {
            return None;
        }
        let sid_ptr = if cls == TOKEN_USER_CLASS {
            (*(aligned_buf.as_ptr() as *const TokenUser)).user.sid
        } else {
            (*(aligned_buf.as_ptr() as *const TokenAppContainerInformation)).token_app_container
        };
        if sid_ptr.is_null() {
            return None;
        }
        let mut sid_w: LPWSTR = null_mut();
        if ConvertSidToStringSidW(sid_ptr, &mut sid_w) == 0 || sid_w.is_null() {
            return None;
        }
        let _sid_guard = LocalMem(sid_w as HLOCAL);
        let mut len = 0usize;
        while *sid_w.add(len) != 0 {
            len += 1;
        }
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(sid_w, len));
        Some(s)
    }
}

impl OsShmRegion {
    pub(crate) fn create_exclusive(name: &str, byte_len: usize) -> io::Result<Self> {
        if byte_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shm byte_len must be > 0",
            ));
        }
        if name.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shm name contains interior NUL",
            ));
        }
        let local_name = format!("Local\\{name}");
        // SAFETY: Win32 FFI calls receive valid handles/pointers; `WinHandle` and `LocalMem`
        // release all acquired handles/buffers on every exit path, and `GetLastError` is read
        // immediately after `CreateFileMappingW` before freeing the security descriptor.
        unsafe {
            let mut tok_raw: HANDLE = null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok_raw) == 0
                || tok_raw.is_null()
            {
                return Err(io::Error::last_os_error());
            }
            let tok = WinHandle(tok_raw);
            let user_sid = query_token_sid_string(tok.as_raw(), TOKEN_USER_CLASS);
            let ac_sid = query_token_sid_string(tok.as_raw(), TOKEN_APP_CONTAINER_SID_CLASS);
            drop(tok);

            let user_sid = user_sid.ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "missing TokenUser SID")
            })?;
            let sddl = match ac_sid {
                Some(ac) => format!("O:{user_sid}D:P(A;;GA;;;{user_sid})(A;;GA;;;{ac})"),
                None => format!("O:{user_sid}D:P(A;;GA;;;{user_sid})"),
            };
            let sddl_w: Vec<u16> = sddl.encode_utf16().chain(Some(0)).collect();
            let mut sd_raw: LPVOID = null_mut();
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl_w.as_ptr(),
                SDDL_REVISION_1,
                &mut sd_raw,
                null_mut(),
            ) == 0
                || sd_raw.is_null()
            {
                return Err(io::Error::last_os_error());
            }
            let sd_guard = LocalMem(sd_raw as HLOCAL);

            let sa = SecurityAttributes {
                n_length: size_of::<SecurityAttributes>() as DWORD,
                lp_security_descriptor: sd_guard.as_raw(),
                b_inherit_handle: 0,
            };
            let name_w: Vec<u16> = local_name.encode_utf16().chain(Some(0)).collect();
            let hi = ((byte_len as u64) >> 32) as DWORD;
            let lo = (byte_len as u64 & 0xFFFF_FFFF) as DWORD;
            let handle_raw = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                &sa,
                PAGE_READWRITE,
                hi,
                lo,
                name_w.as_ptr(),
            );
            let create_err = GetLastError();
            drop(sd_guard);

            if handle_raw.is_null() {
                return Err(io::Error::from_raw_os_error(create_err as i32));
            }
            let handle = WinHandle(handle_raw);
            if create_err == ERROR_ALREADY_EXISTS {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("shared memory mapping {local_name:?} already exists"),
                ));
            }
            let ptr = MapViewOfFile(handle.as_raw(), FILE_MAP_RW, 0, 0, byte_len) as *mut u8;
            if ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle: handle.into_raw(),
                ptr,
                _len: byte_len,
            })
        }
    }

    pub(crate) fn open_existing(
        name: &str,
        byte_len: usize,
        _timeout: std::time::Duration,
    ) -> io::Result<Self> {
        if byte_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shm byte_len must be > 0",
            ));
        }
        if name.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shm name contains interior NUL",
            ));
        }
        let local_name = format!("Local\\{name}");
        let name_w: Vec<u16> = local_name.encode_utf16().chain(Some(0)).collect();
        // SAFETY: `name_w` is NUL-terminated UTF-16; `WinHandle` closes `handle` if
        // `MapViewOfFile` fails, and Windows enforces `byte_len` against the section size.
        unsafe {
            let handle_raw = OpenFileMappingW(FILE_MAP_RW, 0, name_w.as_ptr());
            if handle_raw.is_null() {
                return Err(io::Error::last_os_error());
            }
            let handle = WinHandle(handle_raw);
            let ptr = MapViewOfFile(handle.as_raw(), FILE_MAP_RW, 0, 0, byte_len) as *mut u8;
            if ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle: handle.into_raw(),
                ptr,
                _len: byte_len,
            })
        }
    }

    pub(crate) fn unlink_early(&mut self) -> io::Result<()> {
        Ok(())
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub(crate) fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for OsShmRegion {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.handle` are exclusively owned by `self`; unmapping
        // before closing the mapping handle and clearing both fields prevents double-free.
        unsafe {
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr as LPCVOID);
                self.ptr = null_mut();
            }
            if !self.handle.is_null() {
                CloseHandle(self.handle);
                self.handle = null_mut();
            }
        }
    }
}
