# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Selection of the Kubernetes objects that belong to the benchmarked stack.

The reader lists every type the API server serves in the requested namespaces. This module
decides which of those objects go into the record, by following native references only.

With a target (URL or Kind/namespace/name) the walk starts at the object(s) the target
resolves to and collects two groups.

1. The traffic path and what it depends on:
   - Gateway -> routes -> InferencePool / Service / EndpointSlice -> serving and EPP Pods;
   - ownerReferences UP (cycle-safe, same-namespace and cluster-scoped owners, several
     ownerReferences) and DOWN (prefill and decode partners, generated objects);
   - references by name from a collected object: mounted ConfigMaps (containers,
     initContainers, projected volumes, envFrom), PersistentVolumeClaims, ResourceClaims,
     ServiceAccounts, and any `{kind, name}` reference held in `spec`;
   - routes whose backend is a collected Service or InferencePool, and their Gateways.
2. Objects of any kind that point at the path ("attached"): an object whose `spec` holds a
   `{kind, name}` reference to a collected object (autoscalers, Gateway API policy
   attachment), or whose `spec.selector` / `spec.podSelector` selects a collected Pod
   (NetworkPolicy, PodDisruptionBudget, a monitor, a second Service). An attached object is
   recorded but not followed further, so a shared policy cannot pull in another team's stack.

Without a target the walk starts at every Pod and every object that embeds a Pod template,
and attached objects are followed as well.

In both cases, configuration that nothing refers to is kept as well: an object in the
requested namespaces that has a `spec` (or is a ConfigMap), has no owner, and has no link of
any kind to any workload (see `unreferenced_objects`). Such an object cannot be shown to belong to another
stack, and it may configure this one (a ResourceQuota, a LimitRange, or a custom resource
that is matched by a plain string, such as a Dynamo `DynamoModel`).

No object is selected because of its kind. A custom resource this module has never heard of
is included when a collected object owns it, is owned by it, or references it, when it
references or selects a collected object, and when nothing references it at all. What is
left out: objects linked to some other workload, and objects without a `spec` that nothing
uses (a RoleBinding, an unused ConfigMap, a metrics sample).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from stack_record.scrub import find_mounted_configmap_refs, is_configmap_mounted


@dataclass
class AnchorSpec:
    """Explicit or URL-derived entry anchor for graph discovery."""

    kind: str | None = None
    namespace: str | None = None
    name: str | None = None
    url: str | None = None

    @classmethod
    def parse_ref(cls, ref: str) -> AnchorSpec:
        """Parse 'Kind/namespace/name' or 'Kind/name'."""
        parts = [p.strip() for p in ref.strip().split("/") if p.strip()]
        if len(parts) == 3:
            return cls(kind=parts[0], namespace=parts[1], name=parts[2])
        if len(parts) == 2:
            return cls(kind=parts[0], name=parts[1])
        raise ValueError(f"Invalid target_ref {ref!r}; expected 'Kind/namespace/name' or 'Kind/name'")


@dataclass
class AnchoredGraphResult:
    """Connected component of Kubernetes resources belonging to the benchmarked stack."""

    # Discovered objects, in the order the reader returned them.
    objects: list[dict[str, Any]] = field(default_factory=list)
    # The objects the target resolved to. Empty when the target matched nothing.
    anchors: list[dict[str, Any]] = field(default_factory=list)
    # For each discovered object key, the reference that led to it (debugging aid only).
    edges: dict[str, str] = field(default_factory=dict)
    anchor_resolved: bool = True
    owner_cycles_detected: int = 0


def _obj_meta(obj: dict[str, Any]) -> dict[str, Any]:
    m = obj.get("metadata")
    return m if isinstance(m, dict) else {}


def _obj_key(obj: dict[str, Any]) -> str:
    m = _obj_meta(obj)
    uid = m.get("uid")
    if uid:
        return f"uid:{uid}"
    return f"kn:{obj.get('kind', '')}/{m.get('namespace', '')}/{m.get('name', '')}"


def _matches_selector(obj: dict[str, Any], selector: dict[str, Any] | None) -> bool:
    """Match a Kubernetes label selector (either flat matchLabels dict or {matchLabels, matchExpressions})."""
    if not isinstance(selector, dict) or not selector:
        return False
    labels = _obj_meta(obj).get("labels") or {}
    if not isinstance(labels, dict):
        return False

    if "matchLabels" in selector or "matchExpressions" in selector:
        match_labels = selector.get("matchLabels") or {}
        if isinstance(match_labels, dict):
            for k, v in match_labels.items():
                if str(labels.get(k, "")) != str(v):
                    return False
        for expr in selector.get("matchExpressions") or []:
            if not isinstance(expr, dict):
                continue
            ek = str(expr.get("key") or "")
            op = str(expr.get("operator") or "")
            vals = [str(x) for x in (expr.get("values") or [])]
            present = ek in labels
            lv = str(labels.get(ek, ""))
            if op == "In" and (not present or lv not in vals):
                return False
            if op == "NotIn" and (present and lv in vals):
                return False
            if op == "Exists" and not present:
                return False
            if op == "DoesNotExist" and present:
                return False
        return True

    # Flat Service / InferencePool spec.selector dict.
    for k, v in selector.items():
        if str(labels.get(k, "")) != str(v):
            return False
    return True


def _resolve_target_url_anchors(
    objects: list[dict[str, Any]],
    target_url: str,
) -> list[dict[str, Any]]:
    """Resolve a benchmark URL host to Gateway, HTTPRoute, or Service anchors."""
    parsed = urlparse(target_url if "://" in target_url else f"http://{target_url}")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return []

    matched: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(o: dict[str, Any]) -> None:
        k = _obj_key(o)
        if k not in seen:
            seen.add(k)
            matched.append(o)

    # 1. Kubernetes Service DNS: <svc>.<ns>.svc(.cluster.local) or bare <svc>.
    svc_parts = host.split(".")
    svc_name = svc_parts[0]
    svc_ns = svc_parts[1] if len(svc_parts) >= 3 and svc_parts[2] == "svc" else None

    for obj in objects:
        kind = str(obj.get("kind") or "")
        meta = _obj_meta(obj)
        spec = obj.get("spec") or {}
        if not isinstance(spec, dict):
            continue

        if kind == "Service":
            name = str(meta.get("name") or "").lower()
            ns = str(meta.get("namespace") or "").lower()
            if name == svc_name and (svc_ns is None or ns == svc_ns):
                _add(obj)
            # Also match LoadBalancer IP/hostname in status.loadBalancer.ingress.
            lb = ((obj.get("status") or {}).get("loadBalancer") or {}).get("ingress") or []
            for ing in lb:
                if isinstance(ing, dict) and host in (
                    str(ing.get("ip") or "").lower(),
                    str(ing.get("hostname") or "").lower(),
                ):
                    _add(obj)
        elif _is_route(obj):
            for hn in spec.get("hostnames") or []:
                hn_l = str(hn).lower()
                if hn_l == host or (hn_l.startswith("*.") and host.endswith(hn_l[1:])):
                    _add(obj)
        elif kind == "Gateway":
            for listener in spec.get("listeners") or []:
                if isinstance(listener, dict):
                    hn_l = str(listener.get("hostname") or "").lower()
                    if hn_l and (hn_l == host or (hn_l.startswith("*.") and host.endswith(hn_l[1:]))):
                        _add(obj)
            for addr in (obj.get("status") or {}).get("addresses") or []:
                if isinstance(addr, dict) and str(addr.get("value") or "").lower() == host:
                    _add(obj)

    return matched


def _resolve_explicit_ref(
    objects: list[dict[str, Any]],
    anchor: AnchorSpec,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    want_kind = (anchor.kind or "").lower()
    want_ns = (anchor.namespace or "").lower() if anchor.namespace else None
    want_name = (anchor.name or "").lower()
    for obj in objects:
        kind = str(obj.get("kind") or "").lower()
        meta = _obj_meta(obj)
        ns = str(meta.get("namespace") or "").lower()
        name = str(meta.get("name") or "").lower()
        if want_kind and kind != want_kind:
            continue
        if want_name and name != want_name:
            continue
        if want_ns is not None and ns != want_ns:
            continue
        matched.append(obj)
    return matched


# Reference fields that name an object without stating its kind, with the kind their API
# defines for them. A reference that states its own `kind` needs no entry here.
_DEFAULT_REF_KINDS = {
    "sandboxTemplateRef": "SandboxTemplate",
    "warmPoolRef": "SandboxWarmPool",
    "endpointPickerRef": "Service",
    "extensionRef": "Service",
    "scaleTargetRef": "Deployment",
    "dgdRef": "DynamoGraphDeployment",
}

# Gateway API route fields. The traffic walk follows these itself, in the direction traffic
# flows, so the generic reference rules skip them.
_ROUTE_REF_FIELDS = frozenset({"parentRefs", "backendRefs"})

# Edges that reach an object because a collected object uses it (a mounted ConfigMap, a
# claimed volume, a shared template). Other users of the same object are not part of the stack.
_DEPENDENCY_EDGES = frozenset({"named_ref", "mounted_configmap"})


def _is_route(obj: dict[str, Any]) -> bool:
    """A Gateway API route of any kind (HTTPRoute, GRPCRoute, TCPRoute, ...): it has `spec.parentRefs`."""
    spec = obj.get("spec")
    return isinstance(spec, dict) and isinstance(spec.get("parentRefs"), list)


def _typed_refs(obj: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    """`{kind, name}` references held in `spec`, as (kind, namespace, name).

    A reference is any object-valued field with a string `name` and either a string `kind`
    or a field name whose kind its API fixes (`_DEFAULT_REF_KINDS`). The namespace defaults
    to the referring object's own. Route fields are skipped.
    """
    refs: list[tuple[str, str | None, str]] = []
    own_ns = str(_obj_meta(obj).get("namespace") or "") or None

    def _walk(node: Any, field_name: str) -> None:
        if isinstance(node, dict):
            name = node.get("name")
            if isinstance(name, str) and name:
                kind = node.get("kind")
                if not (isinstance(kind, str) and kind):
                    kind = _DEFAULT_REF_KINDS.get(field_name)
                if kind:
                    ref_ns = node.get("namespace")
                    refs.append((str(kind), str(ref_ns) if isinstance(ref_ns, str) and ref_ns else own_ns, name))
            for key, value in node.items():
                if key in _ROUTE_REF_FIELDS:
                    continue
                _walk(value, str(key))
        elif isinstance(node, list):
            for item in node:
                _walk(item, field_name)

    _walk(obj.get("spec"), "")
    return refs


def _forward_refs(obj: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    """Objects that `obj` refers to by name, as (kind, namespace, name).

    `{kind, name}` references plus the core/v1 fields that name an object with a bare string:
    Pod volumes, DRA claims, and the ServiceAccount.
    """
    refs = _typed_refs(obj)
    ns = str(_obj_meta(obj).get("namespace") or "") or None

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            pvc = node.get("persistentVolumeClaim")
            if isinstance(pvc, dict) and pvc.get("claimName"):
                refs.append(("PersistentVolumeClaim", ns, str(pvc["claimName"])))
            for key, kind in (
                ("resourceClaimName", "ResourceClaim"),
                ("resourceClaimTemplateName", "ResourceClaimTemplate"),
                ("serviceAccountName", "ServiceAccount"),
            ):
                if isinstance(node.get(key), str) and node[key]:
                    refs.append((kind, ns, node[key]))
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(obj.get("spec"))
    # Pod.status.resourceClaimStatuses names the ResourceClaim generated from a template.
    _walk((obj.get("status") or {}).get("resourceClaimStatuses"))
    return refs


def _pod_selectors(obj: dict[str, Any]) -> list[tuple[dict[str, Any], bool]]:
    """Label selectors over Pods held at the top of `spec`, as (selector, empty_selects_all).

    `spec.podSelector` is a meta/v1 LabelSelector, where empty means every Pod in the
    namespace (the form a default-deny NetworkPolicy uses). An empty or absent
    `spec.selector` selects nothing, as on a Service.
    """
    spec = obj.get("spec")
    if not isinstance(spec, dict):
        return []
    out: list[tuple[dict[str, Any], bool]] = []
    selector = spec.get("selector")
    if isinstance(selector, dict) and selector:
        out.append((selector, False))
    pod_selector = spec.get("podSelector")
    if isinstance(pod_selector, dict):
        out.append((pod_selector, True))
    return out


def _pod_templates(obj: dict[str, Any]) -> list[dict[str, Any]]:
    """PodTemplateSpecs embedded anywhere in `spec` (Deployment, LeaderWorkerSet, any CRD)."""
    found: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            inner = node.get("spec")
            if isinstance(inner, dict) and isinstance(inner.get("containers"), list):
                found.append(node)
                return
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(obj.get("spec"))
    return found


def discover_anchored_graph(
    objects: list[dict[str, Any]],
    *,
    target_ref: str | None = None,
    target_url: str | None = None,
) -> AnchoredGraphResult:
    """Discover the connected Kubernetes resource graph behind a benchmark target.

    Traversal starts strictly at the object(s) the target resolves to. When nothing
    matches, the result has `anchor_resolved=False` and no objects: the caller decides what
    to do, and unrelated namespace resources are never returned as a fallback.
    """
    if not (target_ref or target_url):
        raise ValueError("discover_anchored_graph requires target_ref or target_url")

    valid_objects = [o for o in objects if isinstance(o, dict) and o.get("kind") != "Secret"]
    if target_ref:
        anchors = _resolve_explicit_ref(valid_objects, AnchorSpec.parse_ref(target_ref))
    else:
        anchors = _resolve_target_url_anchors(valid_objects, str(target_url))
    if not anchors:
        return AnchoredGraphResult(anchor_resolved=False)
    return _walk(valid_objects, seeds=anchors, seed_edge="anchor", anchors=anchors, follow_attached=False)


def discover_workload_graph(objects: list[dict[str, Any]]) -> AnchoredGraphResult:
    """Discover every object connected to a Pod or Pod template (used when no target is given).

    The walk starts at every Pod and every object that embeds a Pod template, then follows
    the same references as the anchored walk. Objects that point at or select a collected
    object are followed too, so Services, routes, and Gateways in front of the Pods are found.
    """
    valid_objects = [o for o in objects if isinstance(o, dict) and o.get("kind") != "Secret"]
    seeds = [o for o in valid_objects if o.get("kind") == "Pod" or _pod_templates(o)]
    return _walk(valid_objects, seeds=seeds, seed_edge="workload", anchors=[], follow_attached=True)


def unreferenced_objects(
    objects: list[dict[str, Any]],
    workload_graph: AnchoredGraphResult,
) -> list[dict[str, Any]]:
    """Configuration objects that have no owner and are linked to no workload at all.

    `workload_graph` is the result of `discover_workload_graph` over the same objects: every
    object connected to any Pod or Pod template. What is outside it is either derived state
    (it has an owner), has no configuration of its own, or is configuration that Kubernetes
    cannot tie to a workload by reference. Only the last group is returned: objects with a
    `spec`, and ConfigMaps (whose configuration is `data`). A ConfigMap returned here is in
    the unscrubbed record only. The scrubber never publishes a ConfigMap that nothing mounts.
    """
    connected = {_obj_key(o) for o in workload_graph.objects}
    return [
        o
        for o in objects
        if isinstance(o, dict)
        and o.get("kind") != "Secret"
        and _obj_key(o) not in connected
        and (isinstance(o.get("spec"), dict) or o.get("kind") == "ConfigMap")
        and not _obj_meta(o).get("ownerReferences")
    ]


def _walk(
    valid_objects: list[dict[str, Any]],
    *,
    seeds: list[dict[str, Any]],
    seed_edge: str,
    anchors: list[dict[str, Any]],
    follow_attached: bool,
) -> AnchoredGraphResult:
    # Indexes supporting both namespaced and cluster-scoped lookups (Argo CD #24379).
    by_uid: dict[str, dict[str, Any]] = {}
    by_kns_name: dict[tuple[str, str, str], dict[str, Any]] = {}
    by_kind_name_cluster: dict[tuple[str, str], dict[str, Any]] = {}
    children_by_owner_uid: dict[str, list[dict[str, Any]]] = {}
    children_by_owner_kn: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for obj in valid_objects:
        meta = _obj_meta(obj)
        kind = str(obj.get("kind") or "")
        ns = str(meta.get("namespace") or "")
        name = str(meta.get("name") or "")
        uid = str(meta.get("uid") or "")
        if uid:
            by_uid[uid] = obj
        if kind and name:
            by_kns_name[(kind.lower(), ns.lower(), name.lower())] = obj
            if not ns:
                by_kind_name_cluster[(kind.lower(), name.lower())] = obj
        for oref in meta.get("ownerReferences") or []:
            if not isinstance(oref, dict):
                continue
            ouid = str(oref.get("uid") or "")
            okind = str(oref.get("kind") or "").lower()
            oname = str(oref.get("name") or "").lower()
            if ouid:
                children_by_owner_uid.setdefault(ouid, []).append(obj)
            if okind and oname:
                children_by_owner_kn.setdefault((okind, ns.lower(), oname), []).append(obj)
                if ns:
                    # A namespaced object may be owned by a cluster-scoped object.
                    children_by_owner_kn.setdefault((okind, "", oname), []).append(obj)

    discovered: dict[str, dict[str, Any]] = {}
    edges: dict[str, str] = {}
    # Objects recorded because they point at the stack. They are not followed further.
    attached: set[str] = set()

    def _add(obj: dict[str, Any], edge_type: str) -> bool:
        k = _obj_key(obj)
        if k in discovered:
            # Reached again along the traffic path or by ownership: it is more than a
            # dependency or an attachment, so it is followed like any other path object.
            if edge_type not in _DEPENDENCY_EDGES and edges.get(k) in _DEPENDENCY_EDGES:
                edges[k] = edge_type
            return False
        discovered[k] = obj
        edges[k] = edge_type
        return True

    def _attach(obj: dict[str, Any], edge_type: str) -> None:
        if _add(obj, edge_type) and not follow_attached:
            attached.add(_obj_key(obj))

    def _lookup_object(kind: str, ns: str | None, name: str) -> dict[str, Any] | None:
        lk = kind.lower()
        ln = name.lower()
        lns = (ns or "").lower()
        return by_kns_name.get((lk, lns, ln)) or by_kind_name_cluster.get((lk, ln))

    def _followed() -> list[dict[str, Any]]:
        """Collected objects whose own references are followed (everything except attachments)."""
        return [o for k, o in discovered.items() if k not in attached]

    def _name_key(obj: dict[str, Any]) -> tuple[str, str, str]:
        meta = _obj_meta(obj)
        return (
            str(obj.get("kind") or "").lower(),
            str(meta.get("namespace") or "").lower(),
            str(meta.get("name") or "").lower(),
        )

    seed_queue: list[dict[str, Any]] = []
    for seed in seeds:
        if _add(seed, seed_edge):
            seed_queue.append(seed)

    # ------------------------------------------------------------------
    # Traffic path, top down: Gateway -> routes -> InferencePool / Service /
    # EndpointSlice -> serving and EPP Pods.
    # ------------------------------------------------------------------
    all_pods = [o for o in valid_objects if o.get("kind") == "Pod"]
    all_routes = [o for o in valid_objects if _is_route(o)]
    all_slices = [o for o in valid_objects if o.get("kind") == "EndpointSlice"]
    # Workloads with the labels their Pods will carry: (workload, namespace, label sets). A
    # selector is matched against these too, so a stack that is scaled to zero when it is
    # read (a cold-start benchmark) still has its Deployment or LeaderWorkerSet recorded.
    workloads: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
    for obj in valid_objects:
        if obj.get("kind") == "Pod":
            continue
        templates = _pod_templates(obj)
        if templates:
            workloads.append(
                (
                    obj,
                    str(_obj_meta(obj).get("namespace") or ""),
                    [{"metadata": {"labels": (_obj_meta(t).get("labels") or {})}} for t in templates],
                )
            )

    def _select_pods(selector: dict[str, Any], ns: str, pod_edge: str) -> list[dict[str, Any]]:
        """Pods in `ns` the selector matches, and workloads whose Pod template it matches."""
        found: list[dict[str, Any]] = []
        for p in all_pods:
            if str(_obj_meta(p).get("namespace") or "") == ns and _matches_selector(p, selector):
                if _add(p, pod_edge):
                    found.append(p)
        for workload, w_ns, label_sets in workloads:
            if w_ns == ns and any(_matches_selector(labels, selector) for labels in label_sets):
                if _add(workload, f"{pod_edge}_template"):
                    found.append(workload)
        return found

    routing_q = list(seed_queue)
    while routing_q:
        cur = routing_q.pop(0)
        kind = str(cur.get("kind") or "")
        meta = _obj_meta(cur)
        ns = str(meta.get("namespace") or "")
        name = str(meta.get("name") or "")
        spec = cur.get("spec") or {}
        if not isinstance(spec, dict):
            spec = {}

        if kind == "Gateway":
            for route in all_routes:
                rspec = route.get("spec") or {}
                rns = str(_obj_meta(route).get("namespace") or "")
                for pref in rspec.get("parentRefs") or []:
                    if not isinstance(pref, dict):
                        continue
                    p_name = str(pref.get("name") or "")
                    p_ns = str(pref.get("namespace") or rns)
                    if p_name == name and p_ns == ns:
                        if _add(route, "gateway_route"):
                            routing_q.append(route)

        elif _is_route(cur):
            # Pull in parent Gateways too if the route was the anchor.
            for pref in spec.get("parentRefs") or []:
                if isinstance(pref, dict) and pref.get("name"):
                    gw = _lookup_object(
                        str(pref.get("kind") or "Gateway"),
                        str(pref.get("namespace") or ns),
                        str(pref["name"]),
                    )
                    if gw is not None:
                        _add(gw, "route_parent")
            for rule in spec.get("rules") or []:
                if not isinstance(rule, dict):
                    continue
                for bref in rule.get("backendRefs") or []:
                    if not isinstance(bref, dict) or not bref.get("name"):
                        continue
                    b_kind = str(bref.get("kind") or "Service")
                    b_ns = str(bref.get("namespace") or ns)
                    target = _lookup_object(b_kind, b_ns, str(bref["name"]))
                    if target is not None and _add(target, "route_backend"):
                        routing_q.append(target)

        elif kind == "InferencePool":
            # Gateway API Inference Extension: InferencePool selects serving Pods directly.
            pool_sel = spec.get("selector")
            if isinstance(pool_sel, dict) and pool_sel:
                routing_q.extend(_select_pods(pool_sel, ns, "inferencepool_pod"))
            # Optional endpointPickerRef (v1) or extensionRef (v1alpha2) -> EPP Service -> EPP Pods.
            epp_ref = spec.get("endpointPickerRef") or spec.get("extensionRef")
            if isinstance(epp_ref, dict) and epp_ref.get("name"):
                epp_kind = str(epp_ref.get("kind") or "Service")
                epp_ns = str(epp_ref.get("namespace") or ns)
                epp_obj = _lookup_object(epp_kind, epp_ns, str(epp_ref["name"]))
                if epp_obj is not None and _add(epp_obj, "inferencepool_epp"):
                    routing_q.append(epp_obj)

        elif kind == "Service":
            svc_sel = spec.get("selector")
            if isinstance(svc_sel, dict) and svc_sel:
                routing_q.extend(_select_pods(svc_sel, ns, "service_pod"))
            else:
                # Selectorless Service: resolve via EndpointSlice labeled kubernetes.io/service-name.
                for es in all_slices:
                    es_meta = _obj_meta(es)
                    es_labels = es_meta.get("labels") or {}
                    if (
                        str(es_meta.get("namespace") or "") == ns
                        and str(es_labels.get("kubernetes.io/service-name") or "") == name
                    ):
                        _add(es, "service_endpointslice")
                        for ep in es.get("endpoints") or []:
                            if not isinstance(ep, dict):
                                continue
                            tref = ep.get("targetRef") or {}
                            if isinstance(tref, dict) and str(tref.get("kind") or "") == "Pod":
                                tpod = _lookup_object(
                                    "Pod",
                                    str(tref.get("namespace") or ns),
                                    str(tref.get("name") or ""),
                                )
                                if tpod is not None and _add(tpod, "endpointslice_pod"):
                                    routing_q.append(tpod)

    # ------------------------------------------------------------------
    # The remaining rules repeat until nothing new is found, so an object
    # reached late (for example a Gateway found through a route that
    # references a collected backend) also gets its owners and dependents.
    # ------------------------------------------------------------------
    owner_cycles = 0
    up_expanded: set[str] = set()
    down_expanded: set[str] = set()
    refs_expanded: set[str] = set()

    while True:
        size_before = len(discovered)

        # ownerReferences UP. Each object is expanded once, so the walk terminates on any
        # input, including reference cycles.
        up_queue: list[tuple[dict[str, Any], frozenset[str]]] = [
            (obj, frozenset({_obj_key(obj)})) for obj in _followed() if _obj_key(obj) not in up_expanded
        ]
        while up_queue:
            cur, lineage = up_queue.pop(0)
            cur_key = _obj_key(cur)
            if cur_key in up_expanded:
                continue
            up_expanded.add(cur_key)
            meta = _obj_meta(cur)
            ns = str(meta.get("namespace") or "")
            for oref in meta.get("ownerReferences") or []:
                if not isinstance(oref, dict):
                    continue
                ouid = str(oref.get("uid") or "")
                okind = str(oref.get("kind") or "")
                oname = str(oref.get("name") or "")
                parent = by_uid.get(ouid) if ouid else None
                if parent is None and okind and oname:
                    parent = _lookup_object(okind, ns, oname)
                if parent is None:
                    continue
                pkey = _obj_key(parent)
                if pkey in lineage:
                    owner_cycles += 1
                    continue
                _add(parent, "owner_up")
                attached.discard(pkey)
                up_queue.append((parent, lineage | {pkey}))

        # ownerReferences DOWN from every followed object (sibling Pods of a shared owner,
        # objects a Gateway or Service controller generated, ResourceClaims generated for a Pod).
        down_queue: list[dict[str, Any]] = [obj for obj in _followed() if _obj_key(obj) not in down_expanded]
        while down_queue:
            cur = down_queue.pop(0)
            cur_key = _obj_key(cur)
            if cur_key in down_expanded:
                continue
            down_expanded.add(cur_key)
            meta = _obj_meta(cur)
            uid = str(meta.get("uid") or "")
            kind = str(cur.get("kind") or "").lower()
            ns = str(meta.get("namespace") or "").lower()
            name = str(meta.get("name") or "").lower()

            kids: list[dict[str, Any]] = []
            if uid:
                kids.extend(children_by_owner_uid.get(uid, []))
            if kind and name:
                kids.extend(children_by_owner_kn.get((kind, ns, name), []))
            for child in kids:
                child_key = _obj_key(child)
                if child_key == cur_key:
                    continue
                _add(child, "owner_down")
                attached.discard(child_key)
                down_queue.append(child)

        # References by name from every followed object (PersistentVolumeClaim, ResourceClaim,
        # ServiceAccount, SandboxTemplate, EPP Service, any `{kind, name}` reference).
        ref_queue = [obj for obj in _followed() if _obj_key(obj) not in refs_expanded]
        while ref_queue:
            cur = ref_queue.pop(0)
            cur_key = _obj_key(cur)
            if cur_key in refs_expanded:
                continue
            refs_expanded.add(cur_key)
            for rkind, rns, rname in _forward_refs(cur):
                target = _lookup_object(rkind, rns, rname)
                if target is None or _obj_key(target) == cur_key:
                    continue
                if _add(target, "named_ref"):
                    ref_queue.append(target)

        # Mounted ConfigMaps (including projected volumes, envFrom, initContainers).
        # Bypasses any Pod label selector (Velero #8816 fix).
        mounted_refs = find_mounted_configmap_refs(_followed())
        for obj in valid_objects:
            if obj.get("kind") == "ConfigMap" and is_configmap_mounted(obj, mounted_refs):
                _add(obj, "mounted_configmap")

        # What other objects may point at: the traffic path and the workloads, but not
        # objects that are only a dependency (another user of a shared ConfigMap, volume, or
        # template is not part of this stack). Without a target every workload in the
        # namespace is collected anyway, so that distinction is not needed.
        pointable = [
            o
            for k, o in discovered.items()
            if k not in attached and (follow_attached or edges.get(k) not in _DEPENDENCY_EDGES)
        ]
        pointable_names = {_name_key(o) for o in pointable}

        # Routes of any kind that reference a collected Service or InferencePool, and their
        # parent Gateways. The route's other backends are not followed.
        backend_names = {_name_key(o) for o in pointable if o.get("kind") in ("Service", "InferencePool")}
        if backend_names:
            for route in all_routes:
                rns = str(_obj_meta(route).get("namespace") or "")
                rspec = route.get("spec") or {}
                if not isinstance(rspec, dict):
                    continue
                matched_route = False
                for rule in rspec.get("rules") or []:
                    if not isinstance(rule, dict):
                        continue
                    for bref in rule.get("backendRefs") or []:
                        if not isinstance(bref, dict) or not bref.get("name"):
                            continue
                        bk = str(bref.get("kind") or "Service").lower()
                        bns = str(bref.get("namespace") or rns).lower()
                        bn = str(bref["name"]).lower()
                        if (bk, bns, bn) in backend_names:
                            matched_route = True
                            break
                if matched_route:
                    _add(route, "reverse_route")
                    attached.discard(_obj_key(route))
                    for pref in rspec.get("parentRefs") or []:
                        if isinstance(pref, dict) and pref.get("name"):
                            gw = _lookup_object(
                                str(pref.get("kind") or "Gateway"),
                                str(pref.get("namespace") or rns),
                                str(pref["name"]),
                            )
                            if gw is not None:
                                _add(gw, "route_parent")
                                attached.discard(_obj_key(gw))

        # Attached by reference: any object whose `spec` holds a `{kind, name}` reference to a
        # collected object (HPA and KEDA `scaleTargetRef`, Gateway API policy `targetRef`,
        # VPA `targetRef`, InferenceObjective `poolRef`, an autoscaling adapter's `dgdRef`).
        for obj in valid_objects:
            if _obj_key(obj) in discovered:
                continue
            for rkind, rns, rname in _typed_refs(obj):
                if (rkind.lower(), (rns or "").lower(), rname.lower()) in pointable_names:
                    _attach(obj, "reference_to_stack")
                    break

        # Attached by selection: any object whose `spec.selector` or `spec.podSelector`
        # selects a collected Pod, or the Pod template of a collected workload (so a stack
        # scaled to zero keeps its Services and policies).
        label_sets: dict[str, list[dict[str, Any]]] = {}
        for obj in pointable:
            ns = str(_obj_meta(obj).get("namespace") or "")
            if obj.get("kind") == "Pod":
                label_sets.setdefault(ns, []).append(obj)
            else:
                for template in _pod_templates(obj):
                    label_sets.setdefault(ns, []).append({"metadata": {"labels": (_obj_meta(template).get("labels") or {})}})
        if label_sets:
            for obj in valid_objects:
                if _obj_key(obj) in discovered:
                    continue
                candidates = label_sets.get(str(_obj_meta(obj).get("namespace") or ""))
                if not candidates:
                    continue
                for selector, empty_selects_all in _pod_selectors(obj):
                    if (not selector and empty_selects_all) or any(_matches_selector(c, selector) for c in candidates):
                        _attach(obj, "selects_stack_pods")
                        break

        if len(discovered) == size_before:
            break

    # Preserve input ordering deterministically.
    ordered = [o for o in valid_objects if _obj_key(o) in discovered]
    return AnchoredGraphResult(
        objects=ordered,
        anchors=list(anchors),
        edges=edges,
        anchor_resolved=True,
        owner_cycles_detected=owner_cycles,
    )
