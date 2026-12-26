"""Golden parity test: the native common-barrier host reproduces the Python
`Composite` executor, trajectory-for-trajectory, on the subset the native path
supports (single-writer `overwrite` stores, equal timestep).

This closes the gap flagged in review: every other native test asserts only
native-vs-native (``borrow == freeze``); none asserted that native reproduces the
*authoritative* Python executor. The model here is a two-process mutual-feedback
loop -- the case that actually exercises cross-process read ordering, which a
single self-feeding process cannot.

What it pins:
  * The Python executor schedules co-scheduled, same-interval processes **Jacobi**
    (every process reads the previous barrier's state), matching the native host's
    ``previous``-epoch binds. (A Gauss-Seidel executor would diverge here.)
  * Parity requires the store to be **overwrite**-typed. With the default numeric
    apply-mode (additive), the Python executor *accumulates* process output while
    native overwrites, so the trajectories diverge -- which is exactly why the
    viva-compiler native lowering rejects non-``Overwrite`` output stores
    (``native.py``: "native pilot requires absolute (overwrite) stores"). This
    test asserts both halves: overwrite -> parity, additive -> divergence.
"""
from pathlib import Path
import csv
import shutil
import subprocess

import pytest

import process_bigraph.native as native
from process_bigraph.native import (
    NativePlan, Module, Wire, Observation, Initial, compile_host, execute,
)
from process_bigraph import Composite, allocate_core
from process_bigraph.tests._parity_doubler import _Doubler


# A non-producer module: on advance it doubles its resident value; `bind` sets
# the value from a wired input; `read` returns it. Net per barrier: y = x * 2,
# where x is the previous barrier's value of the feedback store. Identical
# semantics to the Python `_Doubler` below.
MOCK = r'''
#include "viva_module.h"
#include <stdlib.h>
#include <string.h>
typedef struct {int64_t value; uint64_t tick;} S;
static void *create(const char *cfg,char *e,size_t n){return calloc(1,sizeof(S));}
static int advance(void*o,uint64_t begin,uint64_t end,char*e,size_t n){S*s=o;if(s->tick!=begin)return 1;s->tick=end;s->value=s->value*2;return 0;}
static int read(void*o,const char*p,viva_view*v,char*e,size_t n){S*s=o;memset(v,0,sizeof(*v));v->dtype=VIVA_I64;v->generation=s->tick;v->bytes=8;v->data=&s->value;return 0;}
static int bind(void*o,const char*p,const viva_view*v,char*e,size_t n){S*s=o;if(v->dtype!=VIVA_I64||v->rank!=0||v->bytes!=8)return 1;s->value=*(const int64_t*)v->data;return 0;}
static void close_(void*o){free(o);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"mock",create,advance,read,bind,close_};
const viva_module_v1*viva_get_module_v1(void){return &api;}
'''

# Expected trajectory of (sa, sb) over 3 barriers from sa=1, sb=3, under
# Jacobi + overwrite: sa' = 2*sb_prev, sb' = 2*sa_prev.
EXPECTED = [(6, 2), (4, 12), (24, 8)]


def _python_trajectory(out_type, steps=3):
    # One class, two instances; set the output-port type for this run.
    _Doubler.out_type = out_type
    addr = 'local:!process_bigraph.tests._parity_doubler._Doubler'
    core = allocate_core()
    state = {
        'sa': 1,
        'sb': 3,
        'A': {'_type': 'process', 'address': addr, 'config': {},
              'inputs': {'x': ['sb']}, 'outputs': {'y': ['sa']}, 'interval': 1.0},
        'B': {'_type': 'process', 'address': addr, 'config': {},
              'inputs': {'x': ['sa']}, 'outputs': {'y': ['sb']}, 'interval': 1.0},
    }
    composite = Composite({'state': state}, core=core)
    traj = []
    for _ in range(steps):
        composite.run(1.0)
        traj.append((int(composite.state['sa']), int(composite.state['sb'])))
    return traj


def _native_trajectory(tmp_path):
    if not shutil.which('gcc') or not shutil.which('g++'):
        pytest.skip('native toolchain missing')
    src = tmp_path / 'mock.c'
    src.write_text(MOCK)
    lib = tmp_path / 'mock.so'
    subprocess.run(
        ['gcc', '-std=c11', '-shared', '-fPIC', str(src),
         '-I', str(Path(native.__file__).parent), '-o', str(lib)],
        check=True)
    t = ('i64', ())
    a = Module('a', 'process', str(lib), '', {'x': t}, {'y': t})
    b = Module('b', 'process', str(lib), '', {'x': t}, {'y': t})
    plan = NativePlan(
        'parity', 1, 3, (a, b),
        (Wire('a', 'y', 'b', 'x', 'previous'), Wire('b', 'y', 'a', 'x', 'previous')),
        (Observation('sa', 'a', 'y'), Observation('sb', 'b', 'y')),
        (Initial('a', 'y', (1,)), Initial('b', 'y', (3,))))
    host = compile_host(tmp_path / 'host')
    rows = list(csv.DictReader(execute(host, plan, tmp_path / 'run').open()))
    return [(int(r['sa']), int(r['sb'])) for r in rows]


def test_native_matches_python_executor_overwrite(tmp_path):
    """On overwrite stores, native reproduces the Python executor exactly."""
    native_traj = _native_trajectory(tmp_path)
    python_traj = _python_trajectory('overwrite[integer]')
    assert native_traj == EXPECTED
    assert python_traj == EXPECTED
    assert native_traj == python_traj


def test_additive_default_diverges_hence_lowering_rejects_it():
    """The default (additive) apply-mode accumulates in Python but overwrites in
    native, so they diverge -- documenting why the native lowering requires
    overwrite stores. (vc native.py rejects non-Overwrite outputs fail-closed.)"""
    additive = _python_trajectory('integer')
    assert additive != EXPECTED  # Python accumulates: (7,5),(17,19),(55,53)
    assert additive[0] == (7, 5)
