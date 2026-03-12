from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    user_feedback: str
    status: str

def processor_node(state: State):
    # This will now have the data injected via update_state
    print(f"\n--- Agent processing feedback: {state['user_feedback']} ---")
    return {"status": "Complete"}

# 1. Setup Graph
builder = StateGraph(State)
builder.add_node("processor", processor_node)
builder.add_edge(START, "processor")
builder.add_edge("processor", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_before=["processor"])

# 2. Execution Loop
thread_config = {"configurable": {"thread_id": "cli_session_1"}}

while True:
    # Check current state to see if we need to provide initial input or resume
    current_state = graph.get_state(thread_config)
    
    if not current_state.next:
        # FIRST RUN: Provide initial state to get to the first breakpoint
        # This moves the graph from START to the 'processor' interrupt
        input_data = {"user_feedback": "", "status": "pending"}
    else:
        # RESUME: Pass None to continue from the checkpoint
        input_data = None

    # Run until the next breakpoint or completion
    for event in graph.stream(input_data, thread_config, stream_mode="values"):
        pass 
    
    # Get updated state after the stream stops
    state = graph.get_state(thread_config)
    
    if not state.next:
        print("Workflow finished.")
        break

    # 3. CLI Input (The "Wait")
    print(f"\n[Breakpoint reached at: {state.next[0]}]")
    human_input = input("Enter feedback to resume the graph: ")

    # 4. Inject input into the state
    graph.update_state(thread_config, {"user_feedback": human_input})