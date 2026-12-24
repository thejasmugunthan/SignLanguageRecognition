import workflows
from unittest.mock import patch


def test_automatic_workflow_uses_shared_runner():
    with patch.object(workflows.subprocess, "run") as run:
        run.return_value.returncode = 0
        assert workflows.automatic_workflow(resume=True) == 0
        command = run.call_args.args[0]
        assert "sign_language.pipeline.run" in command
        assert "--resume" in command
        assert "--workflow" in command
