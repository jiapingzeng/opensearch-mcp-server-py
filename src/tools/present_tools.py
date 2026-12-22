# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Task-oriented MCP Apps tools: one call renders a view that spans several read-only APIs.

They exist only for hosts that render MCP Apps views. The model gets a short text summary; the
view gets every section in structuredContent.
"""


def resolve_present_tools(enabled_tools: dict) -> dict[str, dict]:
    """Return, per enabled present tool (by its enabled key), whether it can be listed.

    Dependencies are registry keys, matched to enabled entries by their function, so they are
    found under custom display names and in both the single-mode (display name) and multi-mode
    (registry key) registries.
    """
    from .tools import TOOL_REGISTRY

    by_function = {
        id(info['function']): key for key, info in TOOL_REGISTRY.items() if info.get('function')
    }
    enabled_by_registry: dict[str, str] = {}
    for key, info in enabled_tools.items():
        enabled_by_registry.setdefault(by_function.get(id(info.get('function')), key), key)
    plans: dict[str, dict] = {}
    for key, info in enabled_tools.items():
        spec = info.get('ui_present')
        if not spec:
            continue
        names = {
            dep: enabled_tools[enabled_by_registry[dep]].get('display_name') or dep
            for dep in spec['requires']
            if dep in enabled_by_registry
        }
        plans[key] = {
            'listed': all(dep in names for dep in spec['requires']),
            'missing': [dep for dep in spec['requires'] if dep not in names],
            'names': names,
        }
    return plans
