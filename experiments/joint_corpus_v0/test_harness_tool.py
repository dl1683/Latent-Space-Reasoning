import json
import shutil
import tempfile
from pathlib import Path

from .harness_tool import DependencyTool, TOOL_NAME
from .joint_world import World


HERE = Path(__file__).resolve().parent


def test_resident_function_tool():
    state = HERE / 'states/world-r34.npz'
    baseline = World(state)
    with tempfile.TemporaryDirectory() as d:
        isolated = Path(d) / 'world.npz'
        shutil.copyfile(state, isolated)
        tool = DependencyTool(isolated, baseline.pin)
        isolated.unlink()  # even the state file is no longer needed for warm calls
        schema = tool.definition()['function']['parameters']
        assert set(schema['properties']['root']['enum']) == set(baseline.names)
        checked = 0
        for root in baseline.names:
            for direction in ('dependencies', 'dependents'):
                for hops in range(1, 5):
                    args = dict(root=root, direction=direction, hops=hops)
                    result = tool.call(TOOL_NAME, json.dumps(args))
                    assert result == baseline.query(**args)
                    assert result['latent_updates'] == hops - 1
                    assert result['source_replays'] == 0
                    checked += 1
        assert checked == 648
        for name, args in [('other', {}), (TOOL_NAME, {}),
            (TOOL_NAME, dict(root='unknown', hops=4, direction='dependencies')),
            (TOOL_NAME, dict(root='jupyterlab', hops=5, direction='dependencies')),
            (TOOL_NAME, dict(root='jupyterlab', hops=4, direction='dependencies', diagnostic=True))]:
            try:
                tool.call(name, args)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid call accepted')
        try:
            DependencyTool(state, 'wrong-pin')
        except ValueError:
            pass
        else:
            raise AssertionError('wrong pin accepted')
