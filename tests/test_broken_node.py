"""고장 난 노드 하나가 큐를 멈추지 않는지: 실제 worker 반복문과 lease, 작업 실행만 가짜 (해당 버그: V9-006, SDRL-004)."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsft_rebuttal import __main__ as M  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402


def tasks_of(kinds, n=12):
    return [{"id": f"{kinds[i % len(kinds)]}/{i:02d}", "kind": kinds[i % len(kinds)], "after": []} for i in range(n)]


class BrokenNode(unittest.TestCase):
    def run_nodes(self, tasks, nodes, fails=lambda host, t: host.startswith("bad")):
        """nodes: worker 이름. (끝난 id, STOPPED id, {worker: 시작한 id}, {worker: 종료 코드})"""
        me, starts, codes = threading.local(), {n: [] for n in nodes}, {}
        done = set()

        def run(runs, t, code):
            starts[me.name].append(t["id"])
            if fails(me.name, t):
                time.sleep(0.01)
                raise RuntimeError("CUDA error")
            time.sleep(0.1)
            done.add(t["id"])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(M.T, "run", run), mock.patch.object(M.T, "is_done", lambda runs, t: t["id"] in done), \
                mock.patch.object(M.T, "blocked", lambda runs, t, by_id: False), \
                mock.patch.dict(os.environ, {f"{M.PREFIX}_WAIT_SECONDS": "0.05"}):
            def work(name):
                me.name = name
                codes[name] = M.worker(Path(tmp), {"tasks": tasks}, Leases(tmp, code="c", worker=name), True)
            threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in nodes]
            for x in threads:
                x.start()
            for x in threads:
                x.join(30)
            self.assertFalse(any(x.is_alive() for x in threads))
            stopped = [t["id"] for t in tasks if Leases(tmp, code="c").stopped(t["id"])]
            self.assertEqual(list((Path(tmp) / ".workers").glob("*.json")), [])
        return done, stopped, starts, codes

    def test_good_node_finishes_everything(self):
        for bad in (["bad:gpu0:pid1"], ["bad:gpu0:pid1", "bad:gpu1:pid2"]):
            with self.subTest(bad=bad):
                done, stopped, starts, codes = self.run_nodes(tasks_of(["sft", "eval"]), [*bad, "good:gpu0:pid3"])
                self.assertEqual((len(done), stopped), (12, []))
                for n in bad:
                    self.assertLessEqual(len(starts[n]), 3)

    def test_lone_bad_node_stops_after_three_tasks(self):
        done, stopped, starts, codes = self.run_nodes(tasks_of(["sft"]), ["bad:gpu0:pid1"])
        self.assertEqual((len(starts["bad:gpu0:pid1"]), stopped, codes["bad:gpu0:pid1"]), (3, [], 1))

    def test_error_in_one_kind_does_not_stop_a_good_node(self):
        done, stopped, starts, codes = self.run_nodes(tasks_of(["sft", "eval"], 8), ["n1:gpu0:pid1"],
                                                      fails=lambda host, t: t["kind"] == "sft")
        self.assertEqual(len([x for x in done if x.startswith("eval")]), 4)


if __name__ == "__main__":
    unittest.main()
