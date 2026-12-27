"""Wiring semantics check (issue #210, Q7): ``check_wires`` in {off, record, raise}."""
import pytest

from process_bigraph import Composite, Process, Step, allocate_core
from process_bigraph import wire_check
from process_bigraph.wire_check import (
    WireSemanticsError, find_wire_shifts, iter_shifts, update_rule, validate_mode)


class Emit(Process):
    """Returns ``value`` on a port of the configured type every interval."""
    config_schema = {'type': 'string{float}', 'value': 'quote'}

    def inputs(self):
        return {}

    def outputs(self):
        return {'out': self.config['type']}

    def update(self, state, interval):
        return {'out': self.config['value']}


class Watch(Process):
    """Reads a port of the configured type and writes nothing."""
    config_schema = {'type': 'string{float}'}

    def inputs(self):
        return {'level': self.config['type']}

    def outputs(self):
        return {}

    def update(self, state, interval):
        return {}


class EmitStep(Step):
    def inputs(self):
        return {'trigger': 'float'}

    def outputs(self):
        return {'out': 'float'}

    def update(self, state):
        return {'out': 1.0}


class EmitNested(Process):
    def inputs(self):
        return {}

    def outputs(self):
        return {'group': {'amount': 'float', 'label': 'string'}}

    def update(self, state, interval):
        return {'group': {'amount': 1.0, 'label': 'x'}}


@pytest.fixture
def core():
    core = allocate_core()
    for link in (Emit, Watch, EmitStep, EmitNested):
        core.register_link(link.__name__, link)
    return core


def edge(name, config=None, inputs=None, outputs=None, kind='process'):
    node = {'_type': kind, 'address': f'local:{name}', 'config': config or {},
            'inputs': inputs or {}, 'outputs': outputs or {}}
    if kind == 'process':
        node['interval'] = 1.0
    return node


def emit(type_='float', value=1.0, wire=('x',)):
    return edge('Emit', {'type': type_, 'value': value}, outputs={'out': list(wire)})


def watch(type_='overwrite[float]', wire=('x',)):
    return edge('Watch', {'type': type_}, inputs={'level': list(wire)})


def build(core, state, schema=None, mode='record', **config):
    document = {'state': state, 'check_wires': mode, **config}
    if schema:
        document['schema'] = schema
    return Composite(document, core=core)


# ---------------------------------------------------------------------------
# the hazard, end to end
# ---------------------------------------------------------------------------

def test_an_overwrite_reader_silently_turns_a_sum_into_a_replacement(core):
    """The bug this check exists for, with the check off."""
    alone = build(core, {'add': emit(), 'x': 100.0}, mode='off')
    alone.run(3.0)
    assert alone.state['x'] == 103.0

    watched = build(core, {'add': emit(), 'watch': watch(), 'x': 100.0}, mode='off')
    watched.run(3.0)
    assert watched.state['x'] == 1.0
    assert watched.wire_shifts == []


def test_record_names_the_port_the_store_and_the_cause(core):
    composite = build(core, {'add': emit(), 'watch': watch(), 'x': 100.0})
    [shift] = composite.wire_shifts
    assert (shift.path, shift.cls, shift.port, shift.store) == (('add',), 'Emit', 'out', ('x',))
    assert (shift.declared, shift.applied) == ('add', 'replace')
    assert shift.declared_by == ("'watch' input 'level'",)


def test_raise_stops_before_anything_runs(core):
    with pytest.raises(WireSemanticsError) as error:
        build(core, {'add': emit(), 'watch': watch(), 'x': 100.0}, mode='raise')
    message = str(error.value)
    assert "Emit at 'add'" in message and "store 'x'" in message
    assert "'watch' input 'level'" in message


def test_raise_lists_every_shift(core):
    state = {'a': emit(), 'b': emit(), 'watch': watch()}
    with pytest.raises(WireSemanticsError) as error:
        build(core, state, mode='raise')
    assert "'a'" in str(error.value) and "'b'" in str(error.value)


def test_overwrite_writer_beside_an_additive_one(core):
    composite = build(core, {'add': emit(), 'set': emit('overwrite[float]', 50.0), 'x': 100.0})
    assert [shift.path for shift in composite.wire_shifts] == [('add',)]
    assert composite.wire_shifts[0].declared_by == ("'set' output 'out'",)


# ---------------------------------------------------------------------------
# verdicts tied to what the engine does
# ---------------------------------------------------------------------------

# (port type, update, store type, store start, whether the store changes the result)
CASES = [
    ('float', 1.0, 'float', 100.0, False),
    ('float', 1.0, 'overwrite[float]', 100.0, True),
    ('float', 1.0, 'const[float]', 100.0, True),
    ('integer', 1, 'overwrite[integer]', 100, True),
    ('overwrite[float]', 1.0, 'float', 100.0, False),
    ('overwrite[float]', 1.0, 'overwrite[float]', 100.0, False),
    ('string', 'new', 'overwrite[string]', 'old', False),
    ('boolean', True, 'overwrite[boolean]', False, False),
    ('map[float]', {'a': 1.0}, 'map[float]', {'a': 100.0, 'b': 5.0}, False),
    ('map[float]', {'a': 1.0}, 'map[overwrite[float]]', {'a': 100.0, 'b': 5.0}, True),
    ('map[float]', {'a': 1.0}, 'overwrite[map[float]]', {'a': 100.0, 'b': 5.0}, True),
    ('list[float]', [1.0], 'overwrite[list[float]]', [100.0], True),
]


@pytest.mark.parametrize('port, update, store, start, shifted', CASES)
def test_verdict_matches_the_result(core, port, update, store, start, shifted):
    """A store is flagged exactly when it makes the run end somewhere other
    than where the port's own type would have taken it."""
    def final(store_type):
        composite = build(core, {'emit': emit(port, update), 'x': start},
                          schema={'x': store_type})
        composite.run(2.0)
        return composite

    checked = final(store)
    assert bool(checked.wire_shifts) is shifted
    assert (checked.state['x'] != final(port).state['x']) is shifted


# ---------------------------------------------------------------------------
# wiring shapes
# ---------------------------------------------------------------------------

def test_relative_wire_out_of_a_nested_process(core):
    composite = build(core, {
        'outer': {'inner': {'add': emit(wire=('..', 'x'))}, 'x': 0.0},
        'watch': watch(wire=('outer', 'x'))})
    [shift] = composite.wire_shifts
    assert shift.path == ('outer', 'inner', 'add')
    assert shift.store == ('outer', 'x')


def test_nested_port_wiring_is_followed(core):
    composite = build(
        core,
        {'emit': edge('EmitNested', outputs={'group': {'amount': ['p'], 'label': ['q']}})},
        schema={'p': 'overwrite[float]', 'q': 'overwrite[string]'})
    assert [(s.port, s.store) for s in composite.wire_shifts] == [('group.amount', ('p',))]


def test_difference_inside_a_port_names_the_inner_path(core):
    composite = build(core, {'emit': emit('map[float]', {'a': 1.0})},
                      schema={'x': 'map[overwrite[float]]'})
    [shift] = composite.wire_shifts
    assert shift.port == 'out.*' and shift.store == ('x', '*')


def test_steps_are_checked_before_they_run_on_init(core):
    state = {'step': edge('EmitStep', inputs={'trigger': ['t']}, outputs={'out': ['x']}, kind='step'),
             't': 0.0, 'watch': watch()}
    with pytest.raises(WireSemanticsError):
        build(core, state, mode='raise', run_steps_on_init=True)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

def test_off_by_default_and_does_no_work(core, monkeypatch):
    monkeypatch.setattr(wire_check, 'find_wire_shifts',
                        lambda composite: pytest.fail('checked while off'))
    composite = Composite({'state': {'add': emit(), 'watch': watch()}}, core=core)
    assert composite.wire_shifts == []


def test_core_wide_setting(core):
    core.check_wires = 'raise'
    with pytest.raises(WireSemanticsError):
        Composite({'state': {'add': emit(), 'watch': watch()}}, core=core)


def test_unknown_mode_is_rejected(core):
    with pytest.raises(ValueError, match='check_wires'):
        build(core, {'add': emit()}, mode='loud')
    assert validate_mode(None) == 'off'


def test_check_leaves_the_composite_unchanged(core):
    composite = build(core, {'add': emit(), 'watch': watch(), 'x': 100.0}, mode='off')
    before = core.render(composite.schema['x']), composite.state['x']
    assert len(find_wire_shifts(composite)) == 1
    assert (core.render(composite.schema['x']), composite.state['x']) == before


# ---------------------------------------------------------------------------
# unit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('schema, rule', [
    ('float', 'add'), ('integer', 'add'), ('delta', 'add'), ('array[3,float]', 'add'),
    ('maybe[float]', 'add'), ('overwrite[float]', 'replace'), ('maybe[overwrite[float]]', 'replace'),
    ('string', 'replace'), ('boolean', 'replace'), ('const[float]', 'keep'),
    ('list[float]', 'append'), ('map[float]', 'merge'), ('any', None),
])
def test_update_rule(core, schema, rule):
    assert update_rule(core.access(schema)) == rule


def test_types_without_a_single_rule_are_not_judged(core):
    assert list(iter_shifts(core.access('any'), core.access('overwrite[float]'))) == []
