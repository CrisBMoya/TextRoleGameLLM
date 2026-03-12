from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage
from app.agents import narrator_chain, judge_chain
from langgraph.checkpoint.memory import MemorySaver


class GameState(TypedDict):
    """Shared state for the text role game workflow"""
    messages: Annotated[list, add_messages]           # Message history
    game_state: str                                    # Current game state/setting
    user_action: str                                   # Player's action input
    narrator_scenario: str                             # Scenario from narrator
    narrator_narrative: str                            # Narrative description
    judge_success: bool                                # Whether action succeeded
    judge_consequence: str                             # Consequence of action
    judge_impact: str                                  # Impact on game state
    iteration_count: int                               # Loop control counter
    status: str


def narrator_node(state: GameState) -> GameState:
    """
    Generate narrative scenario and description based on current game state.
    """
    response = narrator_chain.invoke({"game_state": state["game_state"]})

    state["narrator_scenario"] = response.get("scenario", "")
    state["narrator_narrative"] = response.get("narrative", "")
    state["messages"] = [AIMessage(content=response.get("narrative", ""))]

    return state


def placeholder_node(state: GameState) -> GameState:
    """
    Placeholder node for user input processing.
    To be filled in later.
    """
    # TODO: Implement user input collection logic
    # This node will handle getting player input and potentially validating it
    return state


def judge_node(state: GameState) -> GameState:
    """
    Evaluate the user's action and determine consequences.
    """
    response = judge_chain.invoke({
        "scenario": state["narrator_scenario"],
        "narrative": state["narrator_narrative"],
        "user_action": state["user_action"]
    })

    state["judge_success"] = response.get("success", False)
    state["judge_consequence"] = response.get("consequence", "")
    state["judge_impact"] = response.get("impact", "")

    # Increment iteration counter to prevent infinite loops
    try:
        state["iteration_count"] += 1
    except:
        state["iteration_count"] = 1

    # Update game state with the impact for the next narrator cycle
    state["game_state"] = f"""
Scenario: {state["narrator_scenario"]}
Narrative: {state["narrator_narrative"]}
Player action: {state["user_action"]}
Was the player action successful?: {state["judge_success"]}
Consequence: {state["judge_consequence"]}
Impact: {state["judge_impact"]}
"""

    state["messages"] = [AIMessage(content=state["judge_consequence"])]

    return state


def should_continue_loop(state: GameState) -> Literal["narrator_node", "end"]:
    """
    Determines whether to loop back to narrator or end the game.

    Returns:
        "narrator_node": Continue the game loop
        "end": End the game
    """
    # Prevent infinite loops with a maximum iteration count
    if state["iteration_count"] >= 30:
        return "end"

    # Continue the loop as long as we haven't hit the limit
    return "narrator_node"

graph_builder = StateGraph(GameState)

# Add nodes
graph_builder.add_node("narrator_node", narrator_node)
graph_builder.add_node("judge_node", judge_node)

# Add edges
graph_builder.add_edge(START, "narrator_node")
graph_builder.add_edge("narrator_node", "judge_node")

# Conditional edge: loop back to narrator or end
graph_builder.add_conditional_edges(
    "judge_node",
    should_continue_loop,
    {
        "narrator_node": "narrator_node",
        "end": END
    }
)

# Compile and return
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory, interrupt_after=["narrator_node"])


thread_config = {"configurable": {"thread_id": "cli_session_1"}}

pass_counter = 0
while True:
    # Check current state to see if we need to provide initial input or resume
    current_state = graph.get_state(thread_config)
    
    if not current_state.next:
        # FIRST RUN: Provide initial state to get to the first breakpoint
        # This moves the graph from START to the 'processor' interrupt
        input_data = {"user_action": "", 
                      "status": "pending", 
                      "game_state": "Roman empire. The player is an slave coming from Persia."}
    else:
        # RESUME: Pass None to continue from the checkpoint
        input_data = None

    # Run until the next breakpoint or completion
    for event in graph.stream(input_data, thread_config, stream_mode="values"):
        # print(pass_counter)
        if (pass_counter % 3) == 0:
            print(event.get("judge_consequence"))
            # print(event.get("judge_impact"))
        if ((pass_counter - 1) % 3) == 0:
            print(event.get("narrator_narrative"))

        pass_counter += 1

    
    # Get updated state after the stream stops
    state = graph.get_state(thread_config)
    
    if not state.next:
        print("Workflow finished.")
        break

    # 3. CLI Input (The "Wait")
    print(f"\n[Breakpoint reached at: {state.next[0]}]")
    human_input = input("Enter feedback to resume the graph: ")

    # 4. Inject input into the state
    graph.update_state(thread_config, {"user_action": human_input})