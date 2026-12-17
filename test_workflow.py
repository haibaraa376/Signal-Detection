"""阶段三编排回归测试。固定模型决策，实际运行图、文件校验和工具。"""

import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import agents, data, records, workflow
from src.agents import InitialPlan, PlannedTool, Review
from src.schemas import DataReference, TaskAnalysis, TaskInput, TaskState, ToolInput
from src.tools import run_tool


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        data.RESULTS.mkdir(exist_ok=True)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=data.RESULTS)))
        stack.enter_context(patch.object(data, "RESULTS", root))
        stack.enter_context(patch.object(records, "DATABASE", root / "test.sqlite3"))
        records.initialize()
        self.stack = stack

    def task(self, samples=()):
        task = TaskState(request=TaskInput(task_id=data.new_task_id(), instruction="执行本地测试",
                                          task_type="自动识别", source="文件导入", data=list(samples)))
        return task

    def register(self, task):
        records.record("task", task.request.task_id, task, create=True)

    def configure(self, *steps, review=None):
        plan = InitialPlan(analysis=TaskAnalysis(task_type="自动识别", objective="执行本地测试"),
                           steps=list(steps))
        self.stack.enter_context(patch.object(workflow, "initial_plan", return_value=plan))
        self.stack.enter_context(patch.object(workflow, "review_plan", return_value=review or Review()))
        self.stack.enter_context(patch.object(workflow, "choose_parameters", return_value={}))

    def iq_uploads(self, task, count):
        inputs = []
        for index in range(count):
            stream = io.BytesIO()
            np.save(stream, np.ones(1024, dtype=np.complex64), allow_pickle=False)
            inputs.extend([(f"{index}.npy", stream),
                           (f"{index}.json", io.BytesIO(b'{"sample_rate_hz": 1000000}'))])
        task.request.data = data.store_attachments(task.request.task_id, inputs)
        self.register(task)

    def test_scope_and_metadata(self):
        task = self.task()
        self.iq_uploads(task, 1)
        request = ToolInput(task_id=data.new_task_id("D"), tool_name="NumPy / SciPy",
                            parameters={"iq_file": task.request.data[0].iq, "analysis": "基础特征"})
        denied = run_tool(request, task=self.task().request)
        self.assertEqual(denied.status, "失败")
        request.task_id = data.new_task_id("D")
        output = run_tool(request, task=task.request)
        self.assertEqual(output.status, "成功", output.error)
        self.assertEqual(output.result["sample_rate_hz"], 1000000)

    def test_agent_decision_format_recovery(self):
        task = self.task()
        plan = InitialPlan(analysis=TaskAnalysis(task_type="自动识别", objective="生成样本"),
                           steps=[PlannedTool(tool="TorchSig", subtask="生成 QPSK 样本")])
        with patch("src.llm.call_text", side_effect=[("invalid", None), (plan.model_dump_json(), None)]) as model:
            decision = agents.initial_plan(task)
        self.assertEqual(decision, plan)
        self.assertEqual(model.call_count, 2)
        self.assertEqual([log.level for log in task.logs], ["ERROR", "INFO"])

    def test_call_limit_keeps_completed_output(self):
        task = self.task()
        self.iq_uploads(task, 2)
        self.configure(PlannedTool(tool="NumPy / SciPy", subtask="分析样本"))
        with patch.object(workflow, "MAX_CALLS", 1):
            workflow.run_task(task)
        state = records.get_record("task", task.request.task_id)
        self.assertEqual(state["status"], "部分完成")
        self.assertEqual(len(state["tool_calls"]), 1)
        self.assertIn("剩余 1 个输入未处理", state["plan"][0]["detail"])
        self.assertIsNotNone(data.published_run(state["tool_calls"][0]["request"]["task_id"]))

    def test_dynamic_dispatch_after_missing_input(self):
        task = self.task()
        self.iq_uploads(task, 1)
        self.configure(PlannedTool(tool="TShark", subtask="检查报文"),
                       review=Review(additions=[PlannedTool(tool="NumPy / SciPy", subtask="分析可用 IQ")],
                                     reason="没有报文，继续分析已有 IQ"))
        workflow.run_task(task)
        state = records.get_record("task", task.request.task_id)
        self.assertEqual(state["status"], "部分完成")
        self.assertEqual([step["status"] for step in state["plan"]], ["跳过", "成功"])
        self.assertEqual(len(state["plan_changes"]), 1)

    def test_real_tool_execution_failure(self):
        task = self.task()
        path = data.store_upload(task.request.task_id, "invalid.npy", io.BytesIO(b"invalid NPY"), 1)
        task.request.data = [DataReference(name="invalid", iq=path)]
        self.register(task)
        self.configure(PlannedTool(tool="NumPy / SciPy", subtask="分析无效 IQ"))
        with patch.object(workflow, "choose_parameters", return_value={"sample_rate_hz": 1000000}):
            workflow.run_task(task)
        state = records.get_record("task", task.request.task_id)
        self.assertEqual(state["status"], "失败")
        self.assertEqual(len(state["tool_calls"]), 1)
        self.assertEqual(state["tool_calls"][0]["status"], "失败")

    def test_restart_marks_interrupted_task_terminal(self):
        task = self.task()
        self.register(task)
        workflow.recover_interrupted_tasks()
        state = records.get_record("task", task.request.task_id)
        self.assertEqual(state["status"], "失败")
        self.assertIn("上次服务退出", state["final_result"]["conclusion"])


if __name__ == "__main__":
    unittest.main()
