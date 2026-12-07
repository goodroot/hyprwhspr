import subprocess
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib' / 'src'))
import nvidia_probe


class NvidiaProbeTests(unittest.TestCase):
    @staticmethod
    def _runner(lspci='', listing='', listing_code=0):
        def run(command, **_kwargs):
            if command == ['lspci']:
                return subprocess.CompletedProcess(command, 0, lspci, '')
            return subprocess.CompletedProcess(command, listing_code, listing, '')
        return run

    def test_arbitrary_gpu_index_is_accepted(self):
        listing = 'GPU 17: NVIDIA RTX (UUID: GPU-test)\n'
        result = nvidia_probe.responding_gpu_listing(
            self._runner('NVIDIA controller', listing), which=lambda _name: '/bin/nvidia-smi')
        self.assertEqual(result, listing.strip())

    def test_multiple_gpus_are_accepted(self):
        listing = 'GPU 4: NVIDIA A\nGPU 12: NVIDIA B\n'
        self.assertEqual(nvidia_probe.responding_gpu_listing(
            self._runner('NVIDIA', listing), which=lambda _name: 'nvidia-smi'), listing.strip())

    def test_missing_hardware_is_rejected_before_driver_probe(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, 'Intel graphics', '')
        self.assertIsNone(nvidia_probe.responding_gpu_listing(run, lambda _name: 'nvidia-smi'))
        self.assertEqual(calls, [['lspci']])

    def test_failed_driver_is_rejected(self):
        self.assertIsNone(nvidia_probe.responding_gpu_listing(
            self._runner('NVIDIA', 'GPU 8: NVIDIA', listing_code=1),
            which=lambda _name: 'nvidia-smi'))


class GpuMemoryTests(unittest.TestCase):
    LISTING = 'GPU-aaaa, 24576\nGPU-bbbb, 4096\n'

    @staticmethod
    def _runner(memory, memory_code=0):
        def run(command, **_kwargs):
            if command == ['lspci']:
                return subprocess.CompletedProcess(command, 0, 'NVIDIA', '')
            if '-L' in command:
                return subprocess.CompletedProcess(command, 0, 'GPU 0: NVIDIA RTX', '')
            return subprocess.CompletedProcess(command, memory_code, memory, '')
        return run

    def _probe(self, visible, listing=LISTING):
        return nvidia_probe.gpu_memory_bytes(self._runner(listing), which=lambda _name: 'nvidia-smi',
                                             visible=visible)

    def test_single_gpu_reports_its_memory(self):
        self.assertEqual(self._probe(None, 'GPU-aaaa, 16376\n'), 16376 * 1024 ** 2)

    def test_unknown_mapping_assumes_the_smallest_gpu(self):
        for visible in (None, '1', '0,1'):
            with self.subTest(visible=visible):
                self.assertEqual(self._probe(visible), 4096 * 1024 ** 2)

    def test_uuid_selects_that_gpu(self):
        self.assertEqual(self._probe('GPU-aaaa'), 24576 * 1024 ** 2)

    def test_hidden_gpus_read_as_zero(self):
        for visible in ('', '-1'):
            with self.subTest(visible=visible):
                self.assertEqual(self._probe(visible), 0)

    def test_garbage_or_no_gpu_reads_as_zero(self):
        self.assertEqual(self._probe(None, '[N/A]\n'), 0)
        self.assertEqual(nvidia_probe.gpu_memory_bytes(
            self._runner(self.LISTING), which=lambda _name: None), 0)


if __name__ == '__main__':
    unittest.main()
