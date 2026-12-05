"""Sample whole-device used memory on a single-GPU benchmark worker."""
import ctypes
import threading

class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]

class PeakVRAM:
    def __init__(self):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)))
        self.stop = threading.Event()
        self.peak = self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML error {code}")

    def sample(self):
        usage = Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(usage)))
        return usage.used

    def poll(self):
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, self.sample())

    def finish(self):
        self.stop.set()
        self.thread.join()
        return max(self.peak, self.sample())
