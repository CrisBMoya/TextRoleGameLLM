from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import HumanInTheLoopMiddleware 
from app.config import GOOGLE_API_KEY

# Narrator Agent - Creates fictional fantasy scenarios based on game state
class narrator_formatter_class(BaseModel):
    scenario: str = Field(description="The fictional fantasy scenario and current setting")
    narrative: str = Field(description="The narrative description of the environment and situation")

narrator_formatter = JsonOutputParser(pydantic_object=narrator_formatter_class)

narrator_template = PromptTemplate(template =
"""
You are a fantasy game narrator. Based on the current game state, create an immersive fictional fantasy setting and scenario.

Game State:
{game_state}

Create a vivid fantasy scenario that sets the scene for the player. End your response by asking the player "What do you do?" to prompt them for their next action.

{format_instructions}
""", input_variables=["game_state"], partial_variables={"format_instructions": narrator_formatter.get_format_instructions()})

narrator_llm = init_chat_model(model="gemini-3-pro-preview", model_provider="google_genai", temperature = 1)
narrator_chain = narrator_template | narrator_llm | narrator_formatter

# game_setting = "Roman empire. The player is an slave coming from Persia."

# narrator_result = narrator_chain.invoke({"game_state":game_setting})

# narrator_scenario = narrator_result.get("scenario")
# narrator_narrative = narrator_result.get("narrative")
# print(narrator_narrative)
# user_reponse = "I ran towards the wall, trying to circle the manticore without being noticed, and if so, using the wall to outmanouver the big beast"

# Judge Agent - Evaluates user actions and determines their consequences
class judge_formatter_class(BaseModel):
    success: bool = Field(description="Whether the user action was successful or not")
    consequence: str = Field(description="The consequence or result of the user action")
    impact: str = Field(description="How this action affects the game state or narrative")

judge_formatter = JsonOutputParser(pydantic_object=judge_formatter_class)

judge_template = PromptTemplate(template =
"""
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
""", input_variables=["scenario", "narrative", "user_action"], partial_variables={"format_instructions": judge_formatter.get_format_instructions()})

judge_llm = init_chat_model(model="gemini-3-pro-preview", model_provider="google_genai", temperature = 1)
judge_chain = judge_template | judge_llm | judge_formatter


# judge_response = judge_chain.invoke({
#     "scenario":narrator_scenario,
#     "narrative":narrator_narrative,
#     "user_action":user_reponse
# })
# judge_result = judge_response.get("success")
# judge_consequence = judge_response.get("consequence")
# judge_impact = judge_response.get("impact")

# print(judge_consequence)
# print(judge_impact)

# game_setting_round2 = f"""
# Scenario: {narrator_scenario}
# Narrative: {narrator_narrative}
# Player action: {user_reponse}
# Was the player action successful?: {judge_result}
# Consequence: {judge_consequence}
# Impact: {judge_impact}
# """
# narrator_result_round2 = narrator_chain.invoke({"game_state":game_setting_round2})

# print(narrator_result_round2.get("narrative"))
