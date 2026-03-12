from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model


# ============================================================================
# STATE DEFINITION
# ============================================================================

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


# ============================================================================
# NARRATOR AGENT SETUP
# ============================================================================

class NarratorFormatterClass(BaseModel):
    scenario: str = Field(description="The fictional fantasy scenario and current setting")
    narrative: str = Field(description="The narrative description of the environment and situation")


narrator_formatter = JsonOutputParser(pydantic_object=NarratorFormatterClass)

narrator_template = PromptTemplate(
    template="""
You are a fantasy game narrator. Based on the current game state, create an immersive fictional fantasy setting and scenario.

Game State:
{game_state}

Create a vivid fantasy scenario that sets the scene for the player. End your response by asking the player "What do you do?" to prompt them for their next action.

{format_instructions}
""",
    input_variables=["game_state"],
    partial_variables={"format_instructions": narrator_formatter.get_format_instructions()}
)

narrator_llm = init_chat_model(
    model="gemini-3-pro-preview",
    model_provider="google_genai",
    temperature=1
)
narrator_chain = narrator_template | narrator_llm | narrator_formatter


# ============================================================================
# JUDGE AGENT SETUP
# ============================================================================

class JudgeFormatterClass(BaseModel):
    success: bool = Field(description="Whether the user action was successful or not")
    consequence: str = Field(description="The consequence or result of the user action")
    impact: str = Field(description="How this action affects the game state or narrative")


judge_formatter = JsonOutputParser(pydantic_object=JudgeFormatterClass)

judge_template = PromptTemplate(
    template="""
You are a game judge. Evaluate the user's action within the fictional scenario and determine its consequences.

Fictional Scenario:
{scenario}

Current Narrative:
{narrative}

User Action:
{user_action}

Based on the scenario, narrative context, and user action, determine:
1. Whether the action was successful
2. What the immediate consequences are
3. How this affects the game state

Provide a balanced and fair judgment that makes narrative sense within the fantasy world.

{format_instructions}
""",
    input_variables=["scenario", "narrative", "user_action"],
    partial_variables={"format_instructions": judge_formatter.get_format_instructions()}
)

judge_llm = init_chat_model(
    model="gemini-3-pro-preview",
    model_provider="google_genai",
    temperature=1
)
judge_chain = judge_template | judge_llm | judge_formatter


# ============================================================================
# NODE FUNCTIONS
# ============================================================================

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


# ============================================================================
# ROUTER FUNCTION
# ============================================================================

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


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def build_game_graph():
    """
    Constructs and compiles the game workflow graph.

    Flow:
    START → narrator_node → placeholder_node → judge_node → [conditional router]
                                                                   ↓
                                                    Does iteration_count < 30?
                                                    ↙                        ↘
                                                narrator_node              END
    """
    graph_builder = StateGraph(GameState)

    # Add nodes
    graph_builder.add_node("narrator_node", narrator_node)
    graph_builder.add_node("placeholder_node", placeholder_node)
    graph_builder.add_node("judge_node", judge_node)

    # Add edges
    graph_builder.add_edge(START, "narrator_node")
    graph_builder.add_edge("narrator_node", "placeholder_node")
    graph_builder.add_edge("placeholder_node", "judge_node")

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
    graph = graph_builder.compile()
    return graph
