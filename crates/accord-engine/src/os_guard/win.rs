//! Windows Job Object subprocess supervision via Win32 FFI (`kernel32`).
//!
//! Inputs: executable path, argument list, optional working directory, and optional stderr log.
//! Outputs: `WinJobChild` bound to a non-inheritable `KILL_ON_JOB_CLOSE` Job Object at spawn time.
//! Invariants: Job Object attachment occurs atomically via `PROC_THREAD_ATTRIBUTE_JOB_LIST` before
//! the child executes, and `terminate_and_wait` verifies the job is empty before returning.

use anyhow::{bail, ensure};
use std::ffi::{OsStr, c_void};
use std::io;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

type BOOL = i32;
type DWORD = u32;
type WORD = u16;
type HANDLE = *mut c_void;
type LPVOID = *mut c_void;
type LPCVOID = *const c_void;
type LPCWSTR = *const u16;
type LPWSTR = *mut u16;
type SIZE_T = usize;
type ULONG_PTR = usize;
type ULONGLONG = u64;
type LARGE_INTEGER = i64;

const HANDLE_FLAG_INHERIT: DWORD = 0x0000_0001;
const JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS: u32 = 3;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: DWORD = 0x0000_2000;
const PROC_THREAD_ATTRIBUTE_HANDLE_LIST: usize = 0x0002_0002;
const PROC_THREAD_ATTRIBUTE_JOB_LIST: usize = 0x0002_000D;
const STARTF_USESTDHANDLES: DWORD = 0x0000_0100;
const EXTENDED_STARTUPINFO_PRESENT: DWORD = 0x0008_0000;
const CREATE_UNICODE_ENVIRONMENT: DWORD = 0x0000_0400;
const CREATE_NO_WINDOW: DWORD = 0x0800_0000;
const WAIT_OBJECT_0: DWORD = 0x0000_0000;
const WAIT_TIMEOUT: DWORD = 0x0000_0102;
const ERROR_MORE_DATA: DWORD = 234;

#[repr(C)]
#[derive(Default)]
pub(super) struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: LARGE_INTEGER,
    per_job_user_time_limit: LARGE_INTEGER,
    limit_flags: DWORD,
    minimum_working_set_size: SIZE_T,
    maximum_working_set_size: SIZE_T,
    active_process_limit: DWORD,
    affinity: ULONG_PTR,
    priority_class: DWORD,
    scheduling_class: DWORD,
}

#[repr(C)]
#[derive(Default)]
pub(super) struct IoCounters {
    read_operation_count: ULONGLONG,
    write_operation_count: ULONGLONG,
    other_operation_count: ULONGLONG,
    read_transfer_count: ULONGLONG,
    write_transfer_count: ULONGLONG,
    other_transfer_count: ULONGLONG,
}

#[repr(C)]
#[derive(Default)]
pub(super) struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: SIZE_T,
    job_memory_limit: SIZE_T,
    peak_process_memory_used: SIZE_T,
    peak_job_memory_used: SIZE_T,
}

#[repr(C)]
struct JobObjectBasicProcessIdList {
    number_of_assigned_processes: DWORD,
    number_of_process_ids_in_list: DWORD,
    process_id_list: [ULONG_PTR; 1],
}

#[repr(C)]
pub(super) struct StartupInfoW {
    cb: DWORD,
    lp_reserved: LPWSTR,
    lp_desktop: LPWSTR,
    lp_title: LPWSTR,
    dw_x: DWORD,
    dw_y: DWORD,
    dw_x_size: DWORD,
    dw_y_size: DWORD,
    dw_x_count_chars: DWORD,
    dw_y_count_chars: DWORD,
    dw_fill_attribute: DWORD,
    dw_flags: DWORD,
    w_show_window: WORD,
    cb_reserved2: WORD,
    lp_reserved2: *mut u8,
    h_std_input: HANDLE,
    h_std_output: HANDLE,
    h_std_error: HANDLE,
}

#[repr(C)]
pub(super) struct StartupInfoExW {
    startup_info: StartupInfoW,
    lp_attribute_list: *mut c_void,
}

#[repr(C)]
pub(super) struct ProcessInformation {
    h_process: HANDLE,
    h_thread: HANDLE,
    dw_process_id: DWORD,
    dw_thread_id: DWORD,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> DWORD;
    fn CloseHandle(h_object: HANDLE) -> BOOL;
    fn SetHandleInformation(h_object: HANDLE, dw_mask: DWORD, dw_flags: DWORD) -> BOOL;
    fn CreateJobObjectW(lp_job_attributes: LPCVOID, lp_name: LPCWSTR) -> HANDLE;
    fn SetInformationJobObject(
        h_job: HANDLE,
        job_object_information_class: u32,
        lp_job_object_information: LPCVOID,
        cb_job_object_information_length: DWORD,
    ) -> BOOL;
    fn QueryInformationJobObject(
        h_job: HANDLE,
        job_object_information_class: u32,
        lp_job_object_information: LPVOID,
        cb_job_object_information_length: DWORD,
        lp_return_length: *mut DWORD,
    ) -> BOOL;
    fn TerminateJobObject(h_job: HANDLE, u_exit_code: u32) -> BOOL;
    fn InitializeProcThreadAttributeList(
        lp_attribute_list: *mut c_void,
        dw_attribute_count: DWORD,
        dw_flags: DWORD,
        lp_size: *mut SIZE_T,
    ) -> BOOL;
    fn UpdateProcThreadAttribute(
        lp_attribute_list: *mut c_void,
        dw_flags: DWORD,
        attribute: usize,
        lp_value: LPCVOID,
        cb_size: SIZE_T,
        lp_previous_value: LPVOID,
        lp_return_size: *mut SIZE_T,
    ) -> BOOL;
    fn DeleteProcThreadAttributeList(lp_attribute_list: *mut c_void);
    fn CreateProcessW(
        lp_application_name: LPCWSTR,
        lp_command_line: LPWSTR,
        lp_process_attributes: LPCVOID,
        lp_thread_attributes: LPCVOID,
        b_inherit_handles: BOOL,
        dw_creation_flags: DWORD,
        lp_environment: LPVOID,
        lp_current_directory: LPCWSTR,
        lp_startup_info: *const StartupInfoW,
        lp_process_information: *mut ProcessInformation,
    ) -> BOOL;
    fn WaitForSingleObject(h_handle: HANDLE, dw_milliseconds: DWORD) -> DWORD;
    fn GetExitCodeProcess(h_process: HANDLE, lp_exit_code: *mut DWORD) -> BOOL;
}

pub(super) struct WinJobChild {
    job: HANDLE,
    process: HANDLE,
    pid: u32,
}

// SAFETY: `WinJobChild` owns two Win32 kernel handles (`job` and `process`) with no thread
// affinity; both may be waited on, queried, terminated, and closed from any thread, and the type
// is not `Sync`, so exclusive ownership prevents concurrent mutation.
unsafe impl Send for WinJobChild {}

impl WinJobChild {
    pub(super) fn pid(&self) -> u32 {
        self.pid
    }

    pub(super) fn wait_timeout_ms(&mut self, timeout_ms: u32) -> anyhow::Result<Option<u32>> {
        let status = unsafe { WaitForSingleObject(self.process, timeout_ms) };
        if status == WAIT_TIMEOUT {
            return Ok(None);
        }
        if status != WAIT_OBJECT_0 {
            return Err(io::Error::last_os_error().into());
        }
        let mut code: DWORD = 0;
        if unsafe { GetExitCodeProcess(self.process, &mut code) } == 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Some(code))
    }

    pub(super) fn terminate_and_wait(&mut self) -> anyhow::Result<()> {
        ensure!(!self.job.is_null(), "job handle already closed");
        if unsafe { TerminateJobObject(self.job, 1) } == 0 {
            return Err(io::Error::last_os_error().into());
        }
        if !self.process.is_null() {
            let status = unsafe { WaitForSingleObject(self.process, 5000) };
            if status != WAIT_OBJECT_0 {
                bail!("WaitForSingleObject failed after TerminateJobObject (status=0x{status:08x})");
            }
        }
        // Confirm EVERY process in the Job Object (root + all descendants) has exited.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let mut list: JobObjectBasicProcessIdList = unsafe { zeroed() };
            let ok = unsafe {
                QueryInformationJobObject(
                    self.job,
                    JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS,
                    &mut list as *mut _ as LPVOID,
                    size_of::<JobObjectBasicProcessIdList>() as DWORD,
                    null_mut(),
                )
            };
            if ok != 0 && list.number_of_assigned_processes == 0 {
                return Ok(());
            }
            if ok == 0 {
                let err = unsafe { GetLastError() };
                if err != ERROR_MORE_DATA {
                    return Err(io::Error::from_raw_os_error(err as i32).into());
                }
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for Windows Job Object to become empty");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for WinJobChild {
    fn drop(&mut self) {
        unsafe {
            if !self.job.is_null() {
                CloseHandle(self.job);
                self.job = null_mut();
            }
            if !self.process.is_null() {
                let _ = WaitForSingleObject(self.process, 5000);
                CloseHandle(self.process);
                self.process = null_mut();
            }
        }
    }
}

fn quote_win_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.chars().any(|c| c == ' ' || c == '\t' || c == '"') {
        return arg.to_string();
    }
    let mut out = String::from("\"");
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            c => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(c);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

fn build_cmdline(exe: &Path, args: &[String]) -> String {
    let mut cmd = quote_win_arg(&exe.to_string_lossy());
    for a in args {
        cmd.push(' ');
        cmd.push_str(&quote_win_arg(a));
    }
    cmd
}

fn to_wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(Some(0)).collect()
}

fn win_env_sort_key(s: &OsStr) -> Vec<u16> {
    s.encode_wide()
        .map(|u| if (b'a' as u16..=b'z' as u16).contains(&u) { u - 32 } else { u })
        .collect()
}

struct ZeroizeWide(Vec<u16>);
impl Drop for ZeroizeWide {
    fn drop(&mut self) {
        // SAFETY: Every `u16` in `self.0` is valid and exclusively owned.
        for u in &mut self.0 { unsafe { std::ptr::write_volatile(u, 0) }; }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

fn build_env_block(env_remove: &[String], env_set: &[(String, String)]) -> io::Result<Option<Vec<u16>>> {
    if env_remove.is_empty() && env_set.is_empty() { return Ok(None); }
    let remove_keys: std::collections::HashSet<Vec<u16>> =
        env_remove.iter().map(|k| win_env_sort_key(OsStr::new(k))).collect();
    let mut map = std::collections::BTreeMap::<Vec<u16>, (Vec<u16>, Vec<u16>)>::new();
    for (k, v) in std::env::vars_os() {
        let sort_key = win_env_sort_key(&k);
        if !remove_keys.contains(&sort_key) {
            map.insert(sort_key, (k.encode_wide().collect(), v.encode_wide().collect()));
        }
    }
    for (k, v) in env_set {
        if k.is_empty() || k.contains(['=', '\0']) || v.contains('\0') {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid child env entry"));
        }
        map.insert(win_env_sort_key(OsStr::new(k)), (k.encode_utf16().collect(), v.encode_utf16().collect()));
    }
    let mut block = Vec::new();
    for (k, v) in map.into_values() { block.extend(k.into_iter().chain([b'=' as u16]).chain(v).chain([0])); }
    if block.is_empty() { block.push(0); }
    block.push(0);
    Ok(Some(block))
}

pub(super) fn spawn_in_kill_on_close_job(
    exe: &Path,
    args: &[String],
    cwd: Option<&Path>,
    stderr_log: Option<&Path>,
    env_remove: &[String],
    env_set: &[(String, String)],
) -> io::Result<WinJobChild> {
    use std::os::windows::io::AsRawHandle;

    let mut env_block = build_env_block(env_remove, env_set)?.map(ZeroizeWide);

    let stderr_file = match stderr_log {
        Some(path) => {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?;
            let raw = f.as_raw_handle() as HANDLE;
            if unsafe { SetHandleInformation(raw, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Some((f, raw))
        }
        None => None,
    };

    unsafe {
        let job = CreateJobObjectW(null(), null());
        if job.is_null() {
            return Err(io::Error::last_os_error());
        }
        if SetHandleInformation(job, HANDLE_FLAG_INHERIT, 0) == 0 {
            let err = io::Error::last_os_error();
            CloseHandle(job);
            return Err(err);
        }
        let mut limits: JobObjectExtendedLimitInformation = zeroed();
        limits.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            &limits as *const _ as LPCVOID,
            size_of::<JobObjectExtendedLimitInformation>() as DWORD,
        ) == 0
        {
            let err = io::Error::last_os_error();
            CloseHandle(job);
            return Err(err);
        }

        let attr_count: DWORD = if stderr_file.is_some() { 2 } else { 1 };
        let mut attr_size: SIZE_T = 0;
        InitializeProcThreadAttributeList(null_mut(), attr_count, 0, &mut attr_size);
        let mut attr_buf = vec![0u64; attr_size.div_ceil(8)];
        let attr_list = attr_buf.as_mut_ptr() as *mut c_void;
        if InitializeProcThreadAttributeList(attr_list, attr_count, 0, &mut attr_size) == 0 {
            let err = io::Error::last_os_error();
            CloseHandle(job);
            return Err(err);
        }

        let mut job_list = [job];
        if UpdateProcThreadAttribute(
            attr_list,
            0,
            PROC_THREAD_ATTRIBUTE_JOB_LIST,
            job_list.as_mut_ptr() as LPCVOID,
            size_of::<HANDLE>(),
            null_mut(),
            null_mut(),
        ) == 0
        {
            let err = io::Error::last_os_error();
            DeleteProcThreadAttributeList(attr_list);
            CloseHandle(job);
            return Err(err);
        }

        let mut si: StartupInfoExW = zeroed();
        si.startup_info.cb = size_of::<StartupInfoExW>() as DWORD;
        si.lp_attribute_list = attr_list;
        let mut inherit_handles: BOOL = 0;
        let mut handle_list = [null_mut::<c_void>()];
        if let Some((_, raw_err)) = stderr_file.as_ref() {
            handle_list[0] = *raw_err;
            if UpdateProcThreadAttribute(
                attr_list,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handle_list.as_mut_ptr() as LPCVOID,
                size_of::<HANDLE>(),
                null_mut(),
                null_mut(),
            ) == 0
            {
                let err = io::Error::last_os_error();
                DeleteProcThreadAttributeList(attr_list);
                CloseHandle(job);
                return Err(err);
            }
            si.startup_info.dw_flags = STARTF_USESTDHANDLES;
            si.startup_info.h_std_input = null_mut();
            si.startup_info.h_std_output = *raw_err;
            si.startup_info.h_std_error = *raw_err;
            inherit_handles = 1;
        }
        let mut pi: ProcessInformation = zeroed();

        let exe_w = to_wide(exe.as_os_str());
        let cmdline = build_cmdline(exe, args);
        let mut cmd_w = to_wide(OsStr::new(&cmdline));
        let cwd_w = cwd.map(|p| to_wide(p.as_os_str()));

        let creation_flags = EXTENDED_STARTUPINFO_PRESENT
            | CREATE_NO_WINDOW
            | if env_block.is_some() { CREATE_UNICODE_ENVIRONMENT } else { 0 };
        let ok = CreateProcessW(
            exe_w.as_ptr(),
            cmd_w.as_mut_ptr(),
            null(),
            null(),
            inherit_handles,
            creation_flags,
            env_block.as_mut().map_or(null_mut(), |v| v.0.as_mut_ptr() as LPVOID),
            cwd_w.as_ref().map_or(null(), |v| v.as_ptr()),
            &si.startup_info as *const StartupInfoW,
            &mut pi,
        );
        let err = io::Error::last_os_error();
        DeleteProcThreadAttributeList(attr_list);
        drop(stderr_file);

        if ok == 0 {
            CloseHandle(job);
            return Err(err);
        }
        CloseHandle(pi.h_thread);
        Ok(WinJobChild {
            job,
            process: pi.h_process,
            pid: pi.dw_process_id,
        })
    }
}

#[cfg(test)]
pub(super) fn verify_abi_layout() {
    use std::mem::{align_of, offset_of};
    assert_eq!(size_of::<JobObjectBasicLimitInformation>(), 64);
    assert_eq!(align_of::<JobObjectBasicLimitInformation>(), 8);
    assert_eq!(size_of::<IoCounters>(), 48);
    assert_eq!(size_of::<JobObjectExtendedLimitInformation>(), 144);
    assert_eq!(offset_of!(JobObjectExtendedLimitInformation, io_info), 64);
    assert_eq!(offset_of!(JobObjectExtendedLimitInformation, process_memory_limit), 112);
    assert_eq!(size_of::<StartupInfoW>(), 104);
    assert_eq!(size_of::<StartupInfoExW>(), 112);
    assert_eq!(offset_of!(StartupInfoExW, lp_attribute_list), 104);
    assert_eq!(size_of::<ProcessInformation>(), 24);
}

#[cfg(test)]
pub(super) fn is_pid_alive(pid: u32) -> bool {
    const PROCESS_SYNCHRONIZE: DWORD = 0x0010_0000;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(dw_desired_access: DWORD, b_inherit_handle: BOOL, dw_process_id: DWORD) -> HANDLE;
    }
    unsafe {
        let h = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if h.is_null() {
            return false;
        }
        let status = WaitForSingleObject(h, 0);
        CloseHandle(h);
        status == WAIT_TIMEOUT
    }
}
