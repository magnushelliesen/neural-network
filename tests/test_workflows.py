import re
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "run-tests.yml"


def test_run_tests_workflow_uses_available_python_version():
    content = WORKFLOW.read_text(encoding="utf-8")

    match = re.search(
        r"uses:\s*actions/setup-python@v\d+\s*\n\s*with:\s*\n\s*python-version:\s*['\"]?([^'\"\s]+)['\"]?",
        content,
    )
    assert match is not None, "setup-python step with python-version not found"

    version = match.group(1)
    # Pin to the 3.12 minor line so the runner resolves to an available 3.12.x,
    # rather than a patch version (e.g. 3.12.4) the runner image may not provide.
    assert re.fullmatch(r"3\.12", version), (
        f"expected python-version '3.12' (minor line), got {version!r}"
    )
