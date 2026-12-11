"""Test 1: can an ADK LlmAgent talk to the Lehmus Gemma model at all?"""
import asyncio

from google.adk.agents import LlmAgent

from common import make_model, run_once

agent = LlmAgent(
    name="hello_agent",
    model=make_model(),
    instruction="You are a helpful assistant. Answer in one sentence.",
)

if __name__ == "__main__":
    asyncio.run(run_once(agent, "What is the capital of France?"))
