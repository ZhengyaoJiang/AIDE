"""
Test AIDE by optimizing a toy sorting algorithm.
The goal is to minimize the number of comparisons.
"""

import subprocess
import sys
import tempfile
import os

from agent import AIDE, AgentConfig, SearchPolicyConfig
from openai_backend import openai_chat, openai_chat_json

# Baseline sorting code to optimize
SOURCE_CODE = '''
import random
import time

def sort_array(arr):
    """Sort the array. Count comparisons."""
    comparisons = 0
    n = len(arr)
    # Simple bubble sort
    for i in range(n):
        for j in range(0, n - i - 1):
            comparisons += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr, comparisons

# Test on random arrays
random.seed(42)
total_comparisons = 0
for _ in range(10):
    test_arr = [random.randint(0, 1000) for _ in range(100)]
    sorted_arr, comps = sort_array(test_arr.copy())
    # Verify correctness
    assert sorted_arr == sorted(test_arr), "Sorting is incorrect!"
    total_comparisons += comps

avg_comparisons = total_comparisons / 10
print(f"comparisons: {avg_comparisons:.1f}")
'''


def execute_code(code: str, timeout: int = 30) -> str:
    """Execute Python code in a subprocess and return output."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        f.flush()
        temp_path = f.name
    
    try:
        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout
        if result.stderr:
            output += "\nSTDERR:\n" + result.stderr
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        if not output.strip():
            output = "[No output produced]"
        return output
    except subprocess.TimeoutExpired:
        return "[Execution timed out]"
    except Exception as e:
        return f"[Execution error: {e}]"
    finally:
        os.unlink(temp_path)


def main():
    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Export it with: export OPENAI_API_KEY='sk-...'")
        sys.exit(1)
    
    print("=" * 60)
    print("AIDE Sorting Algorithm Optimization")
    print("=" * 60)
    print(f"\nGoal: Minimize the number of comparisons")
    print(f"Baseline: Bubble sort (~4950 comparisons for 100 elements)\n")
    
    # Run baseline first
    print("Running baseline...")
    baseline_output = execute_code(SOURCE_CODE)
    print(f"Baseline output: {baseline_output.strip()}\n")
    
    # Configure agent - fewer steps for quick test
    config = AgentConfig(
        steps=5,
        search_policy=SearchPolicyConfig(
            num_drafts=2,
            debug_prob=0.5,
            max_debug_depth=2,
        ),
    )
    
    agent = AIDE(
        config=config,
        source_code=SOURCE_CODE,
        metric_name="comparisons",
        maximize=False,  # We want to MINIMIZE comparisons
        generate_chat=openai_chat,
        eval_chat_json=openai_chat_json,
        additional_instructions=(
            "You must output a COMPLETE runnable Python script that includes BOTH the sorting function AND the test code. "
            "Keep the exact same test structure: run on 10 random arrays of size 100 and print 'comparisons: X.X' at the end. "
            "Implement efficient sorting algorithms like quicksort, mergesort, or heapsort. "
            "The sort_array(arr) function must return (sorted_arr, comparison_count). "
            "You must count every comparison made during sorting. "
            "DO NOT output just the function - include the full test harness that prints the metric."
        ),
    )
    
    print("-" * 60)
    
    for step in range(config.steps):
        print(f"\n>>> Step {step + 1}/{config.steps}")
        
        # Get next candidate
        node = agent.next_candidate()
        print(f"Stage: {node.stage_name}")
        print(f"Plan: {node.plan[:200]}..." if node.plan and len(node.plan) > 200 else f"Plan: {node.plan}")
        
        # Execute the code
        print("Executing...")
        exec_output = execute_code(node.code)
        print(f"Output: {exec_output.strip()[:500] if exec_output.strip() else '[No output]'}")
        
        # Debug: show code snippet if no output
        if not exec_output.strip():
            print(f"Code snippet:\n{node.code[:400]}...")
        
        # Update agent with results
        agent.update_latest_candidate(exec_output)
        
        # Show current status
        if node.is_buggy:
            print("Status: BUGGY")
        else:
            print(f"Status: OK | Metric: {node.metric.value if node.metric else 'N/A'}")
        
        # Show best so far
        best = agent.solution_tree.get_best_node()
        if best and best.metric and best.metric.value is not None:
            print(f"Best so far: {best.metric.value} comparisons")
        
        print("-" * 60)
    
    # Final summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    
    best = agent.solution_tree.get_best_node()
    if best and best.metric and best.metric.value is not None:
        print(f"\nBest result: {best.metric.value} comparisons")
        print(f"Plan: {best.plan}")
        print(f"\nBest code:\n{'-' * 40}")
        print(best.code[:1500] + "..." if len(best.code) > 1500 else best.code)
    else:
        print("\nNo successful solutions found.")
    
    # Token usage summary
    total_input = sum(n.usage.get("input_tokens", 0) for n in agent.solution_tree.nodes)
    total_output = sum(n.usage.get("output_tokens", 0) for n in agent.solution_tree.nodes)
    print(f"\nTotal tokens: {total_input} input, {total_output} output")


if __name__ == "__main__":
    main()

