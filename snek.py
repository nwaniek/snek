#!/usr/bin/env python
#
# MIT License
#
# Copyright (c) 2025-2026 Nicolai Waniek <n@rochus.net>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""snek.py - A dependency manager for Python pipelines.

Concurrency notes:
- self.cache dict mutations from worker threads rely on CPython's GIL for
  per-operation atomicity of dict reads/writes. This is safe for threads but
  NOT for processes.
- The parallel executor (resolve_parallel) is deadlock-free: tasks are submitted
  in topological order, and ThreadPoolExecutor dispatches FIFO. The oldest
  in-flight task always has satisfied dependencies, though blocked workers may
  park threads on deep dependency chains.
- Moving to ProcessPoolExecutor would invalidate GIL-based safety. The cache
  dict would need shared or persistent storage, and introduces single-writer
  concerns for any sidecar database.
- self.cache grows unbounded for long pipelines; add eviction only if needed.
"""

from typing import List, Dict, Optional, Literal, Callable, Any, get_type_hints, get_origin, get_args
from pathlib import Path
from dataclasses import dataclass, is_dataclass
from functools import wraps
import inspect
import hashlib
import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, Future

__version__ = '0.3.0'

# A single key-schema version, folded into every computed key.  Bump whenever
# the encoding of the key changes.
KEY_SCHEMA_VERSION = 2


# Backend-independent canonical hashing (stdlib json only, sha256)

_CANON_HOOKS: dict[type, Callable[[Any], Any]] = {}

def register_canonicalizer(tp: type, fn: Callable[[Any], Any]) -> None:
    """Declare how a custom type reduces to a JSON-stable value for keying."""
    _CANON_HOOKS[tp] = fn


def _canonical(o: Any) -> Any:
    """Reduce o to {dict, list, str, int, bool, None, canonical-float} only.

    Deterministic and independent of the installed JSON backend. Unknown types
    raise rather than silently str()-ing, because a silent fallback is how key
    drift hides.
    """
    if o is None or isinstance(o, (bool, int, str)):
        return o
    if isinstance(o, float):
        if o != o or o in (float("inf"), float("-inf")):
            return {"__float__": repr(o)}
        return format(o, ".17g")
    if isinstance(o, Path):
        return {"__file_sha256__": hash_file(o)}
    if is_dataclass(o) and not isinstance(o, type):
        return {
            "__dc__": type(o).__qualname__,
            "__v__": getattr(type(o), "__schema_version__", 0),
            **{k: _canonical(getattr(o, k)) for k in o.__dataclass_fields__}
        }
    if isinstance(o, dict):
        return {str(k): _canonical(o[k]) for k in sorted(o, key=str)}
    if isinstance(o, (list, tuple)):
        return [_canonical(x) for x in o]
    for tp, fn in _CANON_HOOKS.items():
        if isinstance(o, tp):
            return _canonical(fn(o))
    raise TypeError(
        f"hash_obj cannot canonicalize {type(o)!r}. Register a reducer via "
        f"register_canonicalizer(), or convert the value before hashing."
    )


# Streaming, memoized file hashing (sha256)

_FILE_HASH_CACHE: dict[tuple, str] = {}

def hash_file(file_path, chunk: int = 1 << 20, strict: bool = False) -> str:
    """Streamed content hash, memoized on (path, size, mtime_ns).

    Performance choice, not a security one: a file edited within mtime
    granularity while preserving size would be missed. Acceptable for inputs
    declared immutable; pass strict=True to always re-read.
    """
    p = Path(file_path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if not strict and key in _FILE_HASH_CACHE:
        return _FILE_HASH_CACHE[key]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    digest = h.hexdigest()
    _FILE_HASH_CACHE[key] = digest
    return digest


def hash_obj(obj: Any) -> str:
    """Generate a sha256 hash from a given object using canonical form."""
    payload = json.dumps(
        _canonical(obj), sort_keys=True,
        separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Recursive, annotation-resolved structural signature

def _stable_name(tp) -> str:
    return getattr(tp, "__qualname__", None) or str(tp)


def structural_signature(tp, _seen=None):
    """Advisory recursive shape of a type; must never raise (falls back on error)."""
    _seen = _seen or set()
    if is_dataclass(tp):
        if id(tp) in _seen:
            return {"__ref__": _stable_name(tp)}
        _seen = _seen | {id(tp)}
        try:
            hints = get_type_hints(tp)
        except Exception:
            hints = {k: f.type for k, f in tp.__dataclass_fields__.items()}
        return {
            "__dc__": _stable_name(tp),
            "__v__": getattr(tp, "__schema_version__", 0),
            "fields": {
                k: structural_signature(hints.get(k, object), _seen)
                for k in tp.__dataclass_fields__
            }
        }
    origin = get_origin(tp)
    if origin is not None:
        return {
            "__generic__": _stable_name(origin),
            "args": [structural_signature(a, _seen) for a in get_args(tp)]
        }
    return {"__type__": _stable_name(tp)}


# Advisory source fingerprint

def _func_fingerprint(func) -> str:
    """Best-effort content fingerprint of a function's own bytecode + constants.

    Advisory: Not in the key, because not sufficient. Compared on cache hits
    only, within the same interpreter version (co_code is version-specific), to
    warn that a cached artifact came from a different implementation than the
    current one.
    """
    c = func.__code__
    return hashlib.sha256(c.co_code + repr(c.co_consts).encode()).hexdigest()


# Atomic artifact writes

def _serialize_artifact(serialize_fn, obj, path: Path):
    """Write artifact to path.

    Topological ordering guarantees that within a single pipeline execution, a
    node is only read after all its dependencies have been fully written.
    Cross-process atomicity (two pipelines writing the same artifact) is out of
    scope for the core; callers that need it should implement temp-file +
    os.replace inside their serializer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialize_fn(obj, path)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

@dataclass
class Node:
    name         : str
    unique_id    : str
    cacheable    : bool
    named_deps   : Dict[str, "Node"]
    file_deps    : List["Node"]
    params       : Dict[str, Any]
    func         : Optional[Callable]
    return_type  : Any
    serializer   : Optional[Callable]
    deserializer : Optional[Callable]
    fpath        : Optional[Path]
    is_file      : bool
    version      : str
    fingerprint  : Optional[str]


# Bind dependencies by name, not by position

def _bind_and_call(func, named_deps: dict, file_deps: list, params: dict):
    """Resolve each parameter from, in order: a same-named dependency, a param,
    then the next unconsumed file dependency. Removes positional misbinding."""
    sig = inspect.signature(func)
    has_var_pos = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
    has_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())

    file_iter = iter(file_deps)
    call_kwargs = {}
    consumed_params = set()
    matched_deps = set()

    for pname, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if pname in named_deps:
            call_kwargs[pname] = named_deps[pname]
            matched_deps.add(pname)
        elif pname in params:
            call_kwargs[pname] = params[pname]
            consumed_params.add(pname)
        else:
            try:
                call_kwargs[pname] = next(file_iter)
            except StopIteration:
                if p.default is not inspect.Parameter.empty:
                    pass
                else:
                    raise ValueError(f"{func.__name__}: no value for parameter {pname!r}")

    remaining_files = list(file_iter)
    unmatched_deps = {k: v for k, v in named_deps.items() if k not in matched_deps}

    positional_extra = []
    if remaining_files:
        if has_var_pos:
            positional_extra.extend(remaining_files)
        else:
            raise TypeError(f"{func.__name__}: unbound file-dependency value(s)")

    if unmatched_deps:
        if has_var_pos:
            positional_extra.extend(unmatched_deps.values())
        elif has_var_kw:
            call_kwargs.update(unmatched_deps)
        else:
            raise TypeError(
                f"{func.__name__}: dependencies {sorted(unmatched_deps)} match no "
                f"parameter. Target name must equal parameter name, or use the "
                f"requires-dict form."
            )

    extra_params = {k: params[k] for k in params if k not in consumed_params}
    if extra_params:
        if has_var_kw:
            call_kwargs.update(extra_params)
        else:
            raise TypeError(f"{func.__name__}: unexpected params {sorted(extra_params)}")

    if positional_extra:
        return func(*positional_extra, **call_kwargs)
    return func(**call_kwargs)


def resolve_file_dep(name: str) -> Path:
    assert name.startswith('@')
    return Path(name[1:])


# ---------------------------------------------------------------------------
# DependencyManager
# ---------------------------------------------------------------------------

class DependencyManager:

    def __init__(self, cache_dir='cache'):
        self.registry: Dict[str, Dict[str, Any]] = {}
        self.nodes = {}
        self.cache = {}
        self.cache_dir = Path(cache_dir)

    # Single source of truth for artifact paths
    def artifact_path(self, name, unique_id, ext=".npz") -> Path:
        return self.cache_dir / f"{name}_{unique_id}{ext}"

    def target(self,
               provides           : Optional[str] = None,
               requires           : Optional[List[str] | Dict[str, str]] = None,
               params             : Dict[str, Any] | Literal['auto'] | None = None,
               *,
               version            : str = "0",
               strict_param_check : bool = False,
               param_source       : Optional[Any] = None,
               cacheable          : bool = True,
               return_type        : Any = None,
               serializer         : Optional[Callable] = None,
               deserializer       : Optional[Callable] = None):

        def decorator(func):
            name = func.__name__ if provides is None else provides
            if name in self.registry:
                raise ValueError(f"Duplicate target '{name}'")

            hints     = get_type_hints(func)
            rtype     = return_type or hints.get('return', None)
            signature = inspect.signature(func)

            # auto determine params
            if params == 'auto':
                params_dict = {
                    k: getattr(param_source, k)
                    for k in signature.parameters
                    if hasattr(param_source, k)
                }
            else:
                params_dict = params or {}

            # strict_param_check must account for **kwargs
            if strict_param_check:
                kinds = [p.kind for p in signature.parameters.values()]
                has_var_kw = inspect.Parameter.VAR_KEYWORD in kinds
                if not has_var_kw:
                    invalid_keys = set(params_dict) - set(signature.parameters)
                    if invalid_keys:
                        raise TypeError(f"{name}: Unrecognized config keys: {sorted(invalid_keys)}")

            # Auto-derive requires, excluding params to avoid conflation
            if requires is not None:
                requires_resolved = requires
                # detect overlap between auto params and explicit requires
                if params == 'auto':
                    req_names = set(requires if isinstance(requires, list) else requires.keys())
                    overlap = set(params_dict) & req_names
                    if overlap:
                        raise TypeError(
                            f"{name}: params='auto' inferred params {sorted(overlap)} "
                            f"that overlap with requires. Use explicit params or adjust requires."
                        )
            else:
                all_param_names = [
                    p.name for p in signature.parameters.values()
                    if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                ]
                requires_resolved = [n for n in all_param_names if n not in params_dict]

            self.registry[name] = {
                "func":         func,
                "cacheable":    cacheable,
                "return_type":  rtype,
                "serializer":   serializer,
                "deserializer": deserializer,
                "requires":     requires_resolved,
                "params":       params_dict,
                "version":      version,
            }

            @wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)

            # Prevent silent bypass on direct call
            wrapper._snek_target = name
            return wrapper

        return decorator


    def build_graph(self, name, verbose=False, _stack=()) -> Node:
        # Cycle detection
        if name in _stack:
            raise ValueError("Dependency cycle: " + " -> ".join([*_stack, name]))
        _stack = (*_stack, name)

        # targeted error for unregistered targets
        if name not in self.registry:
            raise ValueError(
                f"Target '{name}' not known. If '{name}' is a config parameter, "
                f"pass requires=[...] explicitly or move it to params."
            )

        info         = self.registry[name]
        func         = info['func']
        return_type  = info['return_type']
        dependencies = info['requires']
        params       = info['params']
        ser          = info["serializer"]
        deser        = info["deserializer"]
        cacheable    = info["cacheable"]
        ver          = info["version"]

        # Manager owns serializer protocol -> auto-detect from return_type
        if not ser and hasattr(return_type, "serialize"):
            ser = lambda obj, path: obj.serialize(path)
        if not deser and hasattr(return_type, "deserialize"):
            # capture return_type in default arg to avoid late-binding
            deser = lambda path, _rt=return_type: _rt.deserialize(path)

        # Build dependency nodes
        named_dep_nodes = {}
        file_dep_nodes = []

        if isinstance(dependencies, dict):
            for param_name, target_name in dependencies.items():
                if isinstance(target_name, str) and target_name.startswith('@'):
                    fpath = resolve_file_dep(target_name)
                    if not fpath.exists():
                        raise FileNotFoundError(f"File dependency '{fpath}' not found!")
                    fhash = hash_file(fpath)
                    node = Node(target_name[1:], "file_" + fhash, False, {}, [], {},
                                None, None, None, None, fpath, True, "0", None)
                    named_dep_nodes[param_name] = node
                else:
                    subnode = self.build_graph(target_name, verbose, _stack)
                    named_dep_nodes[param_name] = subnode
        else:
            for dep in dependencies:
                if isinstance(dep, str) and dep.startswith('@'):
                    fpath = resolve_file_dep(dep)
                    if not fpath.exists():
                        raise FileNotFoundError(f"File dependency '{fpath}' not found!")
                    fhash = hash_file(fpath)
                    node = Node(dep[1:], "file_" + fhash, False, {}, [], {},
                                None, None, None, None, fpath, True, "0", None)
                    file_dep_nodes.append(node)
                else:
                    subnode = self.build_graph(dep, verbose, _stack)
                    named_dep_nodes[dep] = subnode

        # Build hash input with version and order-invariant parent hashes
        hash_input = {
            "key_schema":    KEY_SCHEMA_VERSION,
            "name":          name,
            "version":       ver,
            "params":        params,
            "parent_hashes": {
                "named": {k: named_dep_nodes[k].unique_id for k in sorted(named_dep_nodes)},
                "files": [n.unique_id for n in file_dep_nodes],
            },
        }

        # Structural signature for return types
        if hasattr(return_type, "structural_hash") and callable(getattr(return_type, "structural_hash")):
            hash_input["return_type"] = return_type.structural_hash()
        elif is_dataclass(return_type) or hasattr(return_type, '__dataclass_fields__'):
            hash_input["return_type"] = structural_signature(return_type)

        unique_id = hash_obj(hash_input)

        # Compute advisory fingerprint
        fingerprint = _func_fingerprint(func) if func else None

        identifier = f"{name}_{unique_id}"
        if identifier in self.nodes:
            if verbose:
                print(f"build_graph: using node '{name} ({unique_id})'")
            node = self.nodes[identifier]
        else:
            if verbose:
                print(f"build_graph: creating node '{name} ({unique_id})'")
            node = Node(name, unique_id, cacheable, named_dep_nodes, file_dep_nodes,
                        params, func, return_type, ser, deser, None, False, ver, fingerprint)
            self.nodes[identifier] = node
        return node


    def _store_fingerprint(self, node, path):
        """Store advisory fingerprint alongside artifact."""
        meta_path = path.with_suffix(path.suffix + '.meta')
        meta = {"fingerprint": node.fingerprint, "python_version": sys.version}
        try:
            with open(meta_path, 'w') as f:
                json.dump(meta, f)
        except OSError:
            pass

    def _check_fingerprint(self, node, path):
        """Warn if cached artifact came from a different implementation."""
        if not node.fingerprint:
            return
        meta_path = path.with_suffix(path.suffix + '.meta')
        if not meta_path.exists():
            return
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("python_version") == sys.version:
                if meta.get("fingerprint") != node.fingerprint:
                    warnings.warn(
                        f"Cached artifact for '{node.name}' was produced by a "
                        f"different implementation; bump its version or clear the cache"
                    )
        except (json.JSONDecodeError, OSError):
            pass


    def _retrieve_from_cache(self, node, use_cache: bool, verbose: bool, indent: str):
        if node.unique_id in self.cache:
            if verbose:
                print(f"{indent}Using memory-cached '{node.name} ({node.unique_id})'")
            return self.cache[node.unique_id]

        if use_cache and node.cacheable and node.deserializer:
            path = self.artifact_path(node.name, node.unique_id)
            result = node.deserializer(path)
            if result is not None:
                if verbose:
                    print(f"{indent}Loaded '{node.name} ({node.unique_id})' from cache")
                self.cache[node.unique_id] = result
                self._check_fingerprint(node, path)
                return result

        return None


    def _artifact_available(self, node, use_cache) -> bool:
        """Check artifact existence without full deserialization when possible."""
        if node.unique_id in self.cache:
            return True
        if use_cache and node.cacheable:
            path = self.artifact_path(node.name, node.unique_id)
            if path.exists():
                return True
            # Fallback for non-file backends (e.g. database): try deserialize
            if node.deserializer:
                result = node.deserializer(path)
                if result is not None:
                    self.cache[node.unique_id] = result
                    return True
        return False


    def resolve(self, node: Node, use_cache: bool = False, verbose: bool = False, indent: str = '') -> Any:
        if verbose:
            print(f"{indent}Resolving '{node.name} ({node.unique_id})'")

        result = self._retrieve_from_cache(node, use_cache, verbose, indent)
        if result is not None:
            return result

        # Resolve named deps (by name) and file deps (positional)
        named_deps_resolved = {}
        for pname, dep in node.named_deps.items():
            if dep.is_file:
                named_deps_resolved[pname] = dep.fpath
            else:
                named_deps_resolved[pname] = self.resolve(dep, use_cache, verbose, indent + '  ')

        file_deps_resolved = [dep.fpath for dep in node.file_deps]

        if not node.func:
            raise RuntimeError(f"No Callable for node '{node.name} ({node.unique_id})'")

        if verbose:
            print(f"{indent}Running '{node.name} ({node.unique_id})'.")

        result = _bind_and_call(node.func, named_deps_resolved, file_deps_resolved, node.params.copy())
        self.cache[node.unique_id] = result

        if use_cache and node.cacheable and node.serializer:
            path = self.artifact_path(node.name, node.unique_id)
            _serialize_artifact(node.serializer, result, path)
            self._store_fingerprint(node, path)

        return result


    def find_dirty_nodes_toposorted(self, node: Node, use_cache: bool) -> list[Node]:
        visited     = set()
        topo_sorted = []
        dirty_cache = {}

        def dfs(n: Node) -> bool:
            if n.unique_id in visited:
                return dirty_cache[n.unique_id]
            visited.add(n.unique_id)

            if n.is_file:
                dirty_cache[n.unique_id] = False
                return False

            # existence-probe dirty check
            if self._artifact_available(n, use_cache):
                dirty_cache[n.unique_id] = False
                return False

            any_dep_dirty = False
            all_deps = list(n.named_deps.values()) + n.file_deps
            for dep in all_deps:
                if dfs(dep):
                    any_dep_dirty = True

            is_dirty = (n.func is not None) or any_dep_dirty
            if is_dirty:
                topo_sorted.append(n)

            dirty_cache[n.unique_id] = is_dirty
            return is_dirty

        dfs(node)
        return topo_sorted


    def resolve_parallel(self, node: Node, use_cache: bool = True, verbose: bool = False):
        dirty_nodes = self.find_dirty_nodes_toposorted(node, use_cache)

        # use 'is not None' instead of truthiness
        if not dirty_nodes:
            obj = self._retrieve_from_cache(node, use_cache, verbose, "")
            if obj is not None:
                return obj
            dirty_nodes.append(node)

        dirty_ids = {n.unique_id for n in dirty_nodes}

        def make_wrapper(n, resolved_named, resolved_files):
            def wrapper():
                named = {k: (v.result() if isinstance(v, Future) else v) for k, v in resolved_named.items()}
                files = [f.result() if isinstance(f, Future) else f for f in resolved_files]
                result = _bind_and_call(n.func, named, files, n.params.copy())
                self.cache[n.unique_id] = result
                if use_cache and n.cacheable and n.serializer:
                    path = self.artifact_path(n.name, n.unique_id)
                    _serialize_artifact(n.serializer, result, path)
                    self._store_fingerprint(n, path)
                return result
            return wrapper

        futures: dict[str, Future] = {}
        with ThreadPoolExecutor() as executor:
            for n in dirty_nodes:
                resolved_named = {}
                resolved_files = []

                for pname, dep in n.named_deps.items():
                    if dep.is_file:
                        resolved_named[pname] = dep.fpath
                    elif dep.unique_id not in dirty_ids:
                        obj = self._retrieve_from_cache(dep, use_cache, verbose, "")
                        resolved_named[pname] = obj
                    else:
                        resolved_named[pname] = futures[dep.unique_id]

                for dep in n.file_deps:
                    resolved_files.append(dep.fpath)

                futures[n.unique_id] = executor.submit(make_wrapper(n, resolved_named, resolved_files))

            final_result = futures[node.unique_id].result()
            return final_result


    def make(self, name, verbose: bool = False, use_cache: bool = True, parallel: bool = False):
        node = self.build_graph(name, verbose)
        if not parallel:
            result = self.resolve(node, use_cache, verbose)
        else:
            result = self.resolve_parallel(node, use_cache)
        return result
