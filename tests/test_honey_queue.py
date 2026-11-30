"""Honey queue: commit_mib validation at queue read and the raised-cap launch gate."""

import unittest

from scripts import honey_queue as queue


class HoneyQueueTest(unittest.TestCase):
    def test_commit_mib_must_be_an_int_in_range_or_absent(self):
        cases = [(None, False), (512, False), (2048, False), (4096, False), (0, True), (False, True),
                 (True, True), ("abc", True), (1024.0, True), (9999, True), (511, True)]
        for value, rejected in cases:
            with self.subTest(value=value):
                arm = {"name": "w"} if value is None else {"name": "w", "commit_mib": value}
                config = {"arms": ["plain", arm]}
                if rejected:
                    with self.assertRaisesRegex(ValueError, "arm 'w'"):
                        queue.commit_mibs(config)
                else:
                    self.assertEqual(queue.commit_mibs(config), {} if value is None else {"w": value})

    def test_raised_caps_reserve_memory_and_default_queues_are_unchanged(self):
        config = {"min_available_gb": 2.0}
        cases = [(512, [512], 1.9, "available memory below 2.0 GiB"), (512, [512, 512], 2.0, None),
                 (2048, [], 2.2, "raised-cap arms need 2.25 GiB, available 2.20"), (2048, [], 2.3, None),
                 (512, [2048], 2.7, "raised-cap arms need 2.75 GiB, available 2.70"), (512, [2048], 2.8, None)]
        for candidate, running, available, expected in cases:
            with self.subTest(candidate=candidate, running=running, available=available):
                self.assertEqual(queue.memory_reason(config, candidate, running, available), expected)


if __name__ == "__main__":
    unittest.main()
