import json
import os
from collections import defaultdict

def analyze_traces(log_filename="agent_traces.jsonl"):
    if not os.path.exists(log_filename):
        print(f"Error: Log file '{log_filename}' not found. Run the agent first to generate traces.")
        return

    sessions = defaultdict(list)
    
    # Read traces
    with open(log_filename, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                session_id = entry.get("session_id", "default")
                sessions[session_id].append(entry)
            except Exception as e:
                print(f"Warning: Failed to parse log line: {e}")

    total_sessions = len(sessions)
    if total_sessions == 0:
        print("No traces found in log file.")
        return

    print("====================================================")
    print("           AGENT DIAGNOSTIC & TRACE REPORT          ")
    print("====================================================\n")

    user_sessions = defaultdict(int)
    node_latencies = defaultdict(list)
    node_failures = defaultdict(int)
    node_successes = defaultdict(int)
    
    tool_latencies = defaultdict(list)
    tool_failures = defaultdict(int)
    tool_successes = defaultdict(int)
    
    loop_sessions = []
    total_anomalies = 0

    for session_id, events in sessions.items():
        # Identify user
        user_id = events[0].get("user_id", "unknown")
        user_sessions[user_id] += 1
        
        node_counts = defaultdict(int)
        
        for event in events:
            ev_type = event.get("event_type")
            details = event.get("details", {})
            
            if ev_type == "node_end":
                node = details.get("node")
                lat = details.get("latency_ms")
                status = details.get("status")
                
                if lat is not None:
                    node_latencies[node].append(lat)
                if status == "success":
                    node_successes[node] += 1
                else:
                    node_failures[node] += 1
                    
            elif ev_type == "tool_end":
                tool = details.get("tool")
                lat = details.get("latency_ms")
                status = details.get("status")
                
                if lat is not None:
                    tool_latencies[tool].append(lat)
                if status == "success":
                    tool_successes[tool] += 1
                else:
                    tool_failures[tool] += 1
                    
            elif ev_type == "node_start":
                node = details.get("node")
                node_counts[node] += 1
                if node_counts[node] > 3:
                    # Potential loop
                    loop_sessions.append((session_id, user_id, node, node_counts[node]))
                    
            elif ev_type == "anomaly_loop_detected":
                total_anomalies += 1

    # Output stats
    report = f"""# Agent Diagnostics and Latency Report

## Session Summary
- **Total Sessions Recorded:** {total_sessions}
- **Active Users:** {dict(user_sessions)}

## Node Performance & Latency (ms)
| Node | Total Calls | Success Rate | Avg Latency (ms) | Min Latency (ms) | Max Latency (ms) |
|---|---|---|---|---|---|
"""
    print(f"Total Sessions Recorded: {total_sessions}")
    print(f"Active Users: {dict(user_sessions)}\n")
    print("Node Latencies:")
    print(f"{'Node':<15} | {'Calls':<6} | {'Success':<8} | {'Avg (ms)':<10} | {'Min (ms)':<10} | {'Max (ms)':<10}")
    print("-" * 75)
    
    for node in sorted(node_latencies.keys()):
        lats = node_latencies[node]
        avg_lat = sum(lats) / len(lats) if lats else 0.0
        min_lat = min(lats) if lats else 0.0
        max_lat = max(lats) if lats else 0.0
        total_calls = node_successes[node] + node_failures[node]
        success_rate = (node_successes[node] / total_calls) * 100 if total_calls > 0 else 0.0
        
        print(f"{node:<15} | {total_calls:<6} | {success_rate:.1f}%   | {avg_lat:<10.1f} | {min_lat:<10.1f} | {max_lat:<10.1f}")
        report += f"| {node} | {total_calls} | {success_rate:.1f}% | {avg_lat:.1f} | {min_lat:.1f} | {max_lat:.1f} |\n"

    report += f"""
## Tool Performance & Latency (ms)
| Tool | Total Calls | Success Rate | Avg Latency (ms) | Min Latency (ms) | Max Latency (ms) |
|---|---|---|---|---|---|
"""
    print("\nTool Latencies:")
    print(f"{'Tool':<25} | {'Calls':<6} | {'Success':<8} | {'Avg (ms)':<10} | {'Min (ms)':<10} | {'Max (ms)':<10}")
    print("-" * 85)
    
    for tool in sorted(tool_latencies.keys()):
        lats = tool_latencies[tool]
        avg_lat = sum(lats) / len(lats) if lats else 0.0
        min_lat = min(lats) if lats else 0.0
        max_lat = max(lats) if lats else 0.0
        total_calls = tool_successes[tool] + tool_failures[tool]
        success_rate = (tool_successes[tool] / total_calls) * 100 if total_calls > 0 else 0.0
        
        print(f"{tool:<25} | {total_calls:<6} | {success_rate:.1f}%   | {avg_lat:<10.1f} | {min_lat:<10.1f} | {max_lat:<10.1f}")
        report += f"| {tool} | {total_calls} | {success_rate:.1f}% | {avg_lat:.1f} | {min_lat:.1f} | {max_lat:.1f} |\n"

    report += f"""
## Loop and Self-Correction Diagnostics
- **Loop Warnings (Visited Node > 3 times in single run):** {len(loop_sessions)}
- **Hard Node Loop Anomaly Events:** {total_anomalies}
"""
    print(f"\nLoop Warnings (Visited same node > 3 times): {len(loop_sessions)}")
    print(f"Hard Loop Anomaly Events: {total_anomalies}")
    
    if loop_sessions:
        print("\nDetail of Loop Sessions:")
        print(f"{'Session ID':<38} | {'User':<10} | {'Node':<10} | {'Visit Count'}")
        print("-" * 75)
        report += "\n### Loop Session Details\n| Session ID | User | Node | Visits |\n|---|---|---|---|\n"
        for sess_id, usr, nd, cnt in loop_sessions:
            print(f"{sess_id:<38} | {usr:<10} | {nd:<10} | {cnt}")
            report += f"| {sess_id} | {usr} | {nd} | {cnt} |\n"
            
    # Save report
    try:
        with open("diagnostics_report.md", "w", encoding="utf-8") as f:
            f.write(report)
        print("\nDiagnostics report written to `diagnostics_report.md`.")
    except Exception as e:
        print(f"Warning: Failed to save diagnostics report: {e}")

if __name__ == '__main__':
    analyze_traces()
