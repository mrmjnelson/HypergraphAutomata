"""
Hypergraph Automata Explorer
Run with: streamlit run hypergraph_automata_app.py
Install deps: pip install streamlit networkx matplotlib
"""

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import copy, json, re
from itertools import combinations

# ─────────────────────────────────────────────
#  Core Hypergraph (fixed from automata.py)
# ─────────────────────────────────────────────

class Hypergraph:
    def __init__(self):
        self.nodes: set = set()
        self.hyperedges: list[tuple] = []

    def copy(self):
        h = Hypergraph()
        h.nodes = set(self.nodes)
        h.hyperedges = list(self.hyperedges)
        return h

    def add_node(self, node):
        self.nodes.add(node)

    def add_hyperedge(self, nodes: list):
        edge = tuple(nodes)
        self.hyperedges.append(edge)
        self.nodes.update(edge)

    def delete_hyperedge(self, edge: tuple):
        if edge in self.hyperedges:
            self.hyperedges.remove(edge)
        # Recompute live nodes
        live = set()
        for e in self.hyperedges:
            live.update(e)
        # Keep nodes that were explicitly added even if edgeless
        self.nodes = self.nodes & (live | (self.nodes - set().union(*self.hyperedges) if self.hyperedges else self.nodes))

    def neighbors(self, node):
        result = set()
        for edge in self.hyperedges:
            if node in edge:
                result.update(n for n in edge if n != node)
        return result

    def predecessor(self, node, edge_index):
        edge = self.hyperedges[edge_index]
        idx = edge.index(node)
        return edge[idx - 1] if idx > 0 else None

    def successor(self, node, edge_index):
        edge = self.hyperedges[edge_index]
        idx = edge.index(node)
        return edge[idx + 1] if idx < len(edge) - 1 else None

    def position(self, node, edge_index):
        return self.hyperedges[edge_index].index(node)

    def change_node_order(self, node, edge_index: int, final_position: int):
        edge = self.hyperedges[edge_index]
        tmp_list = list(edge)
        if node not in tmp_list:
            raise ValueError(f"Node '{node}' not in edge {edge}")
        tmp_list.remove(node)
        tmp_list.insert(final_position, node)
        self.hyperedges[edge_index] = tuple(tmp_list)

    def move_a_node(self, node, initial_eidx: int, final_eidx: int):
        edgeA = list(self.hyperedges[initial_eidx])
        edgeB = list(self.hyperedges[final_eidx])
        if node not in edgeA:
            raise ValueError(f"Node '{node}' not in edge {initial_eidx}")
        edgeA.remove(node)
        edgeB.append(node)
        self.hyperedges[initial_eidx] = tuple(edgeA)
        self.hyperedges[final_eidx] = tuple(edgeB)

    def to_dict(self):
        return {
            "nodes": sorted(self.nodes),
            "hyperedges": [list(e) for e in self.hyperedges],
        }

    @staticmethod
    def from_dict(d: dict):
        h = Hypergraph()
        for n in d.get("nodes", []):
            h.add_node(n)
        for e in d.get("hyperedges", []):
            h.add_hyperedge(e)
        return h

    def __repr__(self):
        return f"Hypergraph(nodes={self.nodes}, edges={self.hyperedges})"


# ─────────────────────────────────────────────
#  Rule Engine
# ─────────────────────────────────────────────

RULE_OPERATIONS = [
    "add_edge",
    "delete_edge",
    "add_node",
    "change_node_order",
    "move_node",
]

CONDITION_TYPES = [
    "edge_exists",
    "node_exists",
    "node_count_equals",
    "edge_count_equals",
    "node_in_edge",
    "nodes_are_neighbors",
    "always",
]


def evaluate_condition(hg: Hypergraph, cond: dict) -> bool:
    ctype = cond["type"]
    if ctype == "always":
        return True
    if ctype == "edge_exists":
        target = tuple(cond["edge"])
        return target in hg.hyperedges
    if ctype == "node_exists":
        return cond["node"] in hg.nodes
    if ctype == "node_count_equals":
        return len(hg.nodes) == int(cond["count"])
    if ctype == "edge_count_equals":
        return len(hg.hyperedges) == int(cond["count"])
    if ctype == "node_in_edge":
        target = tuple(cond["edge"])
        return target in hg.hyperedges and cond["node"] in target
    if ctype == "nodes_are_neighbors":
        return cond["node_b"] in hg.neighbors(cond["node_a"])
    return False


def apply_action(hg: Hypergraph, action: dict) -> str:
    op = action["operation"]
    try:
        if op == "add_edge":
            nodes = action["nodes"]
            hg.add_hyperedge(nodes)
            return f"Added edge {nodes}"
        if op == "delete_edge":
            edge = tuple(action["edge"])
            hg.delete_hyperedge(edge)
            return f"Deleted edge {list(edge)}"
        if op == "add_node":
            node = action["node"]
            hg.add_node(node)
            return f"Added node '{node}'"
        if op == "change_node_order":
            hg.change_node_order(action["node"], int(action["edge_index"]), int(action["position"]))
            return f"Reordered node '{action['node']}' in edge {action['edge_index']} to pos {action['position']}"
        if op == "move_node":
            hg.move_a_node(action["node"], int(action["from_edge"]), int(action["to_edge"]))
            return f"Moved node '{action['node']}' from edge {action['from_edge']} to edge {action['to_edge']}"
    except Exception as exc:
        return f"⚠️ Error applying '{op}': {exc}"
    return "Unknown operation"


def apply_rules(hg: Hypergraph, rules: list[dict]) -> list[str]:
    log = []
    for i, rule in enumerate(rules):
        cond = rule["condition"]
        action = rule["action"]
        matched = evaluate_condition(hg, cond)
        label = rule.get("name", f"Rule {i+1}")
        if matched:
            msg = apply_action(hg, action)
            log.append(f"✅ {label} → {msg}")
        else:
            log.append(f"⬜ {label} — condition not met")
    return log


# ─────────────────────────────────────────────
#  Visualisation
# ─────────────────────────────────────────────

COLORS = plt.cm.Set2.colors  # 8 distinct colours


def draw_hypergraph(hg: Hypergraph, title: str = ""):
    if not hg.nodes:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "Empty hypergraph", ha="center", va="center")
        ax.axis("off")
        return fig

    # Use spring layout via a clique-expanded graph for positions
    G = nx.Graph()
    G.add_nodes_from(hg.nodes)
    for edge in hg.hyperedges:
        for a, b in combinations(edge, 2):
            G.add_edge(a, b)

    pos = nx.spring_layout(G, seed=42, k=2.5)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

    # Draw hyperedge hulls (convex-hull-style ellipses per edge)
    for ei, edge in enumerate(hg.hyperedges):
        color = COLORS[ei % len(COLORS)]
        pts = [pos[n] for n in edge if n in pos]
        if not pts:
            continue
        if len(pts) == 1:
            x, y = pts[0]
            circle = plt.Circle((x, y), 0.12, color=color, alpha=0.25, zorder=1)
            ax.add_patch(circle)
        else:
            # Draw filled polygon approximation
            from matplotlib.patches import FancyBboxPatch
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx, cy = sum(xs)/len(xs), sum(ys)/len(ys)
            # Expand points slightly from centroid
            expanded = [(cx + 1.18*(x-cx), cy + 1.18*(y-cy)) for x,y in pts]
            # Sort by angle for a clean polygon
            import math
            expanded.sort(key=lambda p: math.atan2(p[1]-cy, p[0]-cx))
            poly = plt.Polygon(expanded, closed=True, color=color, alpha=0.22, zorder=1)
            ax.add_patch(poly)
            # Label the edge
            ax.text(cx, cy - 0.18, f"e{ei}", fontsize=7, color=color,
                    ha="center", va="top", alpha=0.8)

    # Draw directed arrows within each edge (order matters)
    for ei, edge in enumerate(hg.hyperedges):
        color = COLORS[ei % len(COLORS)]
        for k in range(len(edge) - 1):
            a, b = edge[k], edge[k+1]
            if a in pos and b in pos:
                x0, y0 = pos[a]; x1, y1 = pos[b]
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="->", color=color,
                                            lw=1.4, alpha=0.6),
                            zorder=2)

    # Draw nodes
    for node in hg.nodes:
        if node not in pos:
            continue
        x, y = pos[node]
        ax.scatter(x, y, s=420, color="white", edgecolors="#333", linewidths=1.8,
                   zorder=3)
        ax.text(x, y, str(node), ha="center", va="center",
                fontsize=10, fontweight="bold", zorder=4)

    # Legend for edges
    patches = [mpatches.Patch(color=COLORS[i % len(COLORS)], alpha=0.6,
                               label=f"e{i}: {list(hg.hyperedges[i])}")
               for i in range(len(hg.hyperedges))]
    if patches:
        ax.legend(handles=patches, loc="upper left", fontsize=8,
                  framealpha=0.7, title="Edges")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  Session-state helpers
# ─────────────────────────────────────────────

def init_state():
    if "hg" not in st.session_state:
        st.session_state.hg = Hypergraph()
    if "rules" not in st.session_state:
        st.session_state.rules = []
    if "history" not in st.session_state:
        st.session_state.history = []   # list of (step_label, hg_dict)
    if "run_log" not in st.session_state:
        st.session_state.run_log = []


def snapshot(label: str):
    st.session_state.history.append(
        (label, copy.deepcopy(st.session_state.hg.to_dict()))
    )


# ─────────────────────────────────────────────
#  UI helpers
# ─────────────────────────────────────────────

def _parse_node_list(text: str) -> list:
    """'a, b, 1, 2' → ['a','b','1','2']"""
    return [t.strip() for t in re.split(r"[,\s]+", text.strip()) if t.strip()]


def condition_form(key_prefix: str) -> dict:
    ctype = st.selectbox("Condition type", CONDITION_TYPES, key=f"{key_prefix}_ctype")
    cond = {"type": ctype}
    if ctype == "edge_exists":
        raw = st.text_input("Edge nodes (comma-separated)", key=f"{key_prefix}_edge")
        cond["edge"] = _parse_node_list(raw)
    elif ctype == "node_exists":
        cond["node"] = st.text_input("Node name", key=f"{key_prefix}_node")
    elif ctype == "node_count_equals":
        cond["count"] = st.number_input("Count", min_value=0, step=1, key=f"{key_prefix}_cnt")
    elif ctype == "edge_count_equals":
        cond["count"] = st.number_input("Count", min_value=0, step=1, key=f"{key_prefix}_ecnt")
    elif ctype == "node_in_edge":
        cond["node"] = st.text_input("Node", key=f"{key_prefix}_nin")
        raw = st.text_input("Edge nodes", key=f"{key_prefix}_ninode")
        cond["edge"] = _parse_node_list(raw)
    elif ctype == "nodes_are_neighbors":
        cond["node_a"] = st.text_input("Node A", key=f"{key_prefix}_na")
        cond["node_b"] = st.text_input("Node B", key=f"{key_prefix}_nb")
    return cond


def action_form(key_prefix: str) -> dict:
    op = st.selectbox("Operation", RULE_OPERATIONS, key=f"{key_prefix}_op")
    action = {"operation": op}
    if op == "add_edge":
        raw = st.text_input("New edge nodes (comma-separated, order matters)",
                             key=f"{key_prefix}_ae_nodes")
        action["nodes"] = _parse_node_list(raw)
    elif op == "delete_edge":
        raw = st.text_input("Edge to delete (comma-separated)",
                             key=f"{key_prefix}_de_edge")
        action["edge"] = _parse_node_list(raw)
    elif op == "add_node":
        action["node"] = st.text_input("Node name", key=f"{key_prefix}_an_node")
    elif op == "change_node_order":
        action["node"] = st.text_input("Node", key=f"{key_prefix}_cno_node")
        action["edge_index"] = st.number_input("Edge index", min_value=0, step=1,
                                                key=f"{key_prefix}_cno_eidx")
        action["position"] = st.number_input("New position (0-based)", min_value=0,
                                              step=1, key=f"{key_prefix}_cno_pos")
    elif op == "move_node":
        action["node"] = st.text_input("Node", key=f"{key_prefix}_mn_node")
        action["from_edge"] = st.number_input("From edge index", min_value=0, step=1,
                                               key=f"{key_prefix}_mn_from")
        action["to_edge"] = st.number_input("To edge index", min_value=0, step=1,
                                             key=f"{key_prefix}_mn_to")
    return action


# ─────────────────────────────────────────────
#  Main App
# ─────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Hypergraph Automata", layout="wide",
                       page_icon="🔷")
    st.title("🔷 Hypergraph Automata Explorer")
    st.caption("Define an initial hypergraph, write rewrite rules, and step the automaton forward.")

    init_state()

    tab_graph, tab_rules, tab_run, tab_json = st.tabs(
        ["📐 Initial Graph", "📜 Rules", "▶️ Run", "🗃️ JSON Import/Export"]
    )

    # ── Tab 1: Build initial graph ────────────────────────────────
    with tab_graph:
        st.header("Build the Initial Hypergraph")
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Add a Hyperedge")
            st.caption("Nodes are created automatically. Enter ordered node names.")
            edge_input = st.text_input("Nodes in edge (comma-separated, order matters)",
                                        placeholder="a, b, c", key="edge_input")
            if st.button("➕ Add Edge"):
                nodes = _parse_node_list(edge_input)
                if len(nodes) >= 1:
                    st.session_state.hg.add_hyperedge(nodes)
                    snapshot(f"Add edge {nodes}")
                    st.success(f"Added edge: {nodes}")
                else:
                    st.warning("Enter at least one node.")

            st.subheader("Add a Standalone Node")
            lone_node = st.text_input("Node name", key="lone_node")
            if st.button("➕ Add Node"):
                if lone_node.strip():
                    st.session_state.hg.add_node(lone_node.strip())
                    snapshot(f"Add node {lone_node.strip()}")
                    st.success(f"Added node: {lone_node.strip()}")

            st.subheader("Remove a Hyperedge")
            if st.session_state.hg.hyperedges:
                edge_opts = {f"e{i}: {list(e)}": i
                             for i, e in enumerate(st.session_state.hg.hyperedges)}
                sel = st.selectbox("Select edge to remove", list(edge_opts.keys()),
                                   key="del_edge_sel")
                if st.button("🗑️ Delete Edge"):
                    idx = edge_opts[sel]
                    edge = st.session_state.hg.hyperedges[idx]
                    st.session_state.hg.delete_hyperedge(edge)
                    snapshot(f"Delete edge e{idx}")
                    st.success(f"Deleted edge {list(edge)}")
            else:
                st.info("No edges yet.")

            if st.button("🔄 Reset Graph"):
                st.session_state.hg = Hypergraph()
                st.session_state.history = []
                st.success("Graph cleared.")

        with col2:
            st.subheader("Current State")
            hg = st.session_state.hg
            st.write(f"**Nodes ({len(hg.nodes)}):** {sorted(hg.nodes)}")
            for i, e in enumerate(hg.hyperedges):
                st.write(f"  `e{i}`: {list(e)}")

            fig = draw_hypergraph(hg, "Initial Hypergraph")
            st.pyplot(fig)
            plt.close(fig)

    # ── Tab 2: Rules ──────────────────────────────────────────────
    with tab_rules:
        st.header("Rewrite Rules")
        st.caption("Each rule: IF condition is met THEN apply action. Rules are checked in order each step.")

        with st.expander("➕ Add a New Rule", expanded=True):
            rule_name = st.text_input("Rule name (optional)", placeholder="e.g. connect lonely node",
                                       key="new_rule_name")
            st.markdown("**Condition**")
            cond = condition_form("new_rule")
            st.markdown("**Action**")
            act = action_form("new_rule")
            if st.button("💾 Save Rule"):
                rule = {"name": rule_name or f"Rule {len(st.session_state.rules)+1}",
                        "condition": cond, "action": act}
                st.session_state.rules.append(rule)
                st.success(f"Rule '{rule['name']}' added.")

        st.subheader(f"Saved Rules ({len(st.session_state.rules)})")
        if not st.session_state.rules:
            st.info("No rules yet. Add one above.")
        for i, rule in enumerate(st.session_state.rules):
            with st.expander(f"Rule {i+1}: {rule['name']}"):
                st.json(rule)
                if st.button(f"🗑️ Delete Rule {i+1}", key=f"del_rule_{i}"):
                    st.session_state.rules.pop(i)
                    st.rerun()

    # ── Tab 3: Run ────────────────────────────────────────────────
    with tab_run:
        st.header("Run the Automaton")

        col_ctrl, col_vis = st.columns([1, 1.4])

        with col_ctrl:
            steps = st.number_input("Steps to run", min_value=1, max_value=100,
                                    value=1, step=1)
            if st.button("▶️ Step Forward", type="primary"):
                if not st.session_state.rules:
                    st.warning("Add at least one rule first.")
                else:
                    all_logs = []
                    for step in range(int(steps)):
                        snapshot(f"Before step {len(st.session_state.history)}")
                        log = apply_rules(st.session_state.hg, st.session_state.rules)
                        all_logs.append((f"Step {len(st.session_state.history)}", log))
                    st.session_state.run_log = all_logs
                    st.success(f"Ran {int(steps)} step(s).")

            if st.button("⏪ Undo Last Step"):
                if len(st.session_state.history) >= 2:
                    st.session_state.history.pop()  # discard current
                    _, prev = st.session_state.history[-1]
                    st.session_state.hg = Hypergraph.from_dict(prev)
                    st.success("Reverted to previous state.")
                elif st.session_state.history:
                    _, prev = st.session_state.history[0]
                    st.session_state.hg = Hypergraph.from_dict(prev)
                    st.success("Reverted to initial state.")
                else:
                    st.warning("Nothing to undo.")

            # Run log
            st.subheader("Execution Log")
            if st.session_state.run_log:
                for step_label, entries in reversed(st.session_state.run_log[-5:]):
                    st.markdown(f"**{step_label}**")
                    for entry in entries:
                        st.write(entry)
            else:
                st.info("Run the automaton to see logs here.")

            # History
            if st.session_state.history:
                st.subheader(f"History ({len(st.session_state.history)} snapshots)")
                step_labels = [h[0] for h in st.session_state.history]
                hist_sel = st.selectbox("Jump to snapshot", range(len(step_labels)),
                                        format_func=lambda i: step_labels[i],
                                        key="hist_sel")
                if st.button("⏩ Restore Snapshot"):
                    _, snap = st.session_state.history[hist_sel]
                    st.session_state.hg = Hypergraph.from_dict(snap)
                    st.success(f"Restored: {step_labels[hist_sel]}")

        with col_vis:
            st.subheader("Current State")
            hg = st.session_state.hg
            st.write(f"**Nodes ({len(hg.nodes)}):** {sorted(hg.nodes)}")
            for i, e in enumerate(hg.hyperedges):
                st.write(f"  `e{i}`: {list(e)}")
            fig = draw_hypergraph(hg, "Current Hypergraph")
            st.pyplot(fig)
            plt.close(fig)

    # ── Tab 4: JSON ───────────────────────────────────────────────
    with tab_json:
        st.header("Import / Export")

        col_ex, col_im = st.columns(2)
        with col_ex:
            st.subheader("Export")
            export_data = {
                "hypergraph": st.session_state.hg.to_dict(),
                "rules": st.session_state.rules,
            }
            st.download_button(
                "⬇️ Download as JSON",
                data=json.dumps(export_data, indent=2),
                file_name="hypergraph_automata.json",
                mime="application/json",
            )
            st.json(export_data)

        with col_im:
            st.subheader("Import")
            uploaded = st.file_uploader("Upload a JSON file", type=["json"])
            if uploaded:
                try:
                    data = json.load(uploaded)
                    if st.button("📥 Load from file"):
                        if "hypergraph" in data:
                            st.session_state.hg = Hypergraph.from_dict(data["hypergraph"])
                        if "rules" in data:
                            st.session_state.rules = data["rules"]
                        st.session_state.history = []
                        snapshot("Imported")
                        st.success("Loaded successfully.")
                except Exception as exc:
                    st.error(f"Failed to parse JSON: {exc}")

            st.subheader("Paste JSON directly")
            raw_json = st.text_area("Paste JSON here", height=200)
            if st.button("📥 Load from text"):
                try:
                    data = json.loads(raw_json)
                    if "hypergraph" in data:
                        st.session_state.hg = Hypergraph.from_dict(data["hypergraph"])
                    if "rules" in data:
                        st.session_state.rules = data["rules"]
                    snapshot("Pasted import")
                    st.success("Loaded.")
                except Exception as exc:
                    st.error(f"Parse error: {exc}")

            st.subheader("Example JSON")
            example = {
                "hypergraph": {
                    "nodes": ["a", "b", "c", "d"],
                    "hyperedges": [["a", "b", "c"], ["b", "d"]]
                },
                "rules": [
                    {
                        "name": "Link b and d if they share an edge",
                        "condition": {"type": "edge_exists", "edge": ["b", "d"]},
                        "action": {"operation": "add_edge", "nodes": ["a", "d"]}
                    }
                ]
            }
            st.code(json.dumps(example, indent=2), language="json")


if __name__ == "__main__":
    main()