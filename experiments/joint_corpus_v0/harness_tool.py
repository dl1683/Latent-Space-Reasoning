"""Resident function-call adapter for the verified dependency world."""
import json

from .joint_world import World


TOOL_NAME = 'lsr_dependency_world'


class DependencyTool:
    def __init__(self, state, expected_pin):
        self.world = World(state)
        if not self.world.ready or self.world.pin != expected_pin:
            raise ValueError('unadmitted or wrong-pin world')

    def definition(self):
        return {'type': 'function', 'function': {
            'name': TOOL_NAME,
            'description': ('Compute bounded dependency or dependent sets over the pinned '
                            'package corpus; counts are directed walks, not unique paths. '
                            'Scope: active base dependencies in the captured environment.'),
            'strict': True,
            'parameters': {'type': 'object', 'additionalProperties': False,
                'properties': {'root': {'type': 'string', 'enum': self.world.names},
                    'hops': {'type': 'integer', 'minimum': 1, 'maximum': self.world.max_hops},
                    'direction': {'type': 'string', 'enum': ['dependencies', 'dependents']}},
                'required': ['root', 'hops', 'direction']}}}

    def call(self, name, arguments):
        if name != TOOL_NAME:
            raise ValueError('unknown tool')
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(args, dict) or set(args) != {'root', 'hops', 'direction'}:
            raise ValueError('invalid tool arguments')
        if not isinstance(args['root'], str) or args['root'] not in self.world.index:
            raise ValueError('unknown corpus entity')
        return self.world.query(**args)
