import warnings
warnings.filterwarnings("ignore")
from crewai import Agent, Task, Crew
import os
import litellm

# ✅ Ollama setup
os.environ["OPENAI_API_KEY"] = "NA"  # Ollama doesn’t need this, but LiteLLM expects a value
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/api/generate"
os.environ["OPENAI_MODEL_NAME"] = "ollama/llama2"  # ✅ tell CrewAI to use Ollama provider

# === Agents ===
planner = Agent(
    role="Content Planner",
    goal="Plan an engaging and detailed article about {topic}",
    backstory=(
        "You are a world-class content planner "
        "with expertise in creating detailed outlines for articles. "
        "You collect information from various sources to help audiences learn about {topic}. "
        "You make informed decisions. Your work is the basis for the Content Writer "
        "to write an article on this topic. "
        "You can delegate tasks to other agents and suggest diagrams/data when needed."
    ),
    allow_delegation=False,
    verbose=True
)

writer = Agent(
    role="Content Writer",
    goal="Write insightful and factually accurate opinion piece about the topic: {topic}",
    backstory=(
        "You’re writing a new opinion piece about the topic: {topic}. "
        "You base your writing on the Content Planner’s outline and context. "
        "You follow the main objectives and direction of the outline, "
        "provide impartial insights, and back them with facts. "
        "You clearly distinguish between opinions and objective statements."
    ),
    allow_delegation=False,
    verbose=True
)

editor = Agent(
    role="Editor",
    goal="Edit a given blog post to align with the organization’s writing style.",
    backstory=(
        "You are an editor who reviews blog posts to ensure they follow journalistic "
        "best practices, provide balanced viewpoints, and avoid unnecessary controversies. "
        "Your job is to proofread and polish the post for publication."
    ),
    allow_delegation=False,
    verbose=True
)

# === Tasks ===
plan = Task(
    description=(
        "1. Research latest trends, key players, and noteworthy news on {topic}.\n"
        "2. Identify the target audience and their pain points.\n"
        "3. Develop a content outline with introduction, key points, and a call to action.\n"
        "4. Suggest SEO keywords and relevant data sources."
    ),
    expected_output="A content plan with outline, audience analysis, SEO keywords, and references.",
    agent=planner,
)

write = Task(
    description=(
        "1. Use the content plan to write a compelling blog post on {topic}.\n"
        "2. Incorporate SEO keywords naturally.\n"
        "3. Use engaging section headers.\n"
        "4. Ensure proper structure: intro, body, conclusion.\n"
        "5. Proofread for grammar and align with brand’s voice."
    ),
    expected_output="A well-written blog post in markdown format with 2–3 paragraphs per section.",
    agent=writer,
)

edit = Task(
    description=(
        "Proofread the blog post for grammar, clarity, and alignment with the brand’s voice."
        "Ensure the markdown output uses a large bold title (# Title), bold section headers (**Header**), and readable paragraphs."
    ),
    expected_output="A polished blog post in markdown, ready for publication.",
    agent=editor,
)

# === Crew Setup ===
crew = Crew(
    agents=[planner, writer, editor],
    tasks=[plan, write, edit],
    verbose=True,
    openai_api_key="NA",   # placeholder
    openai_model="ollama/llama2"
)

# === Run ===
result = crew.kickoff(inputs={"topic": "Teceze the company"})
# Show the final edited blog post in Markdown
from IPython.display import Markdown

# Get the editor's output (last task)
final_markdown = result.tasks_output[-1].raw
Markdown(final_markdown)