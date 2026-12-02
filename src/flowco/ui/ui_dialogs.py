import os

import numpy as np
from flowco.assistant.flowco_assistant import test_openai_key, test_anthropic_key
from flowco.assistant.flowco_keys import has_api_key, set_api_key
from flowco.llm import models
from flowco.llm.assistant import Assistant
from typing import Callable
import pandas as pd
import streamlit as st
from flowco.dataflow.dfg import Node
from flowco.page.output import OutputType
from flowco.ui.ui_page import UIPage
from flowco.util.config import config
from flowco.ui.ui_rerun import st_rerun


@st.dialog("Settings", width="large")
def settings(ui_page: UIPage):

    st.caption(
        "You will have free access to a valid OpenAI API key for the first hour.  You can obtain an OpenAI API key [here](https://platform.openai.com/account/api-keys) or an Anthropic API key [here](https://console.anthropic.com/api-keys).  Your key will be stored on our server and will only be used by you."
    )

    openai_key = st.text_input(
        "OpenAI API Key",
        value="",
        placeholder="Enter new OpenAI API key",
    )

    if openai_key:
        set_api_key("OPENAI_API_KEY", openai_key.strip())


    anthropic_key = st.text_input(
        "Anthropic API Key",
        value="",
        placeholder="Enter new Anthropic API key",
    )

    if anthropic_key:
        set_api_key("ANTHROPIC_API_KEY", anthropic_key.strip())


    if st.button("Test keys"):
        if not has_api_key("OPENAI_API_KEY"):
            st.error("OpenAI API key is not set")
        elif test_openai_key():
            st.success("OpenAI API key is valid")
        else:
            st.error("OpenAI API key is invalid")

        if not has_api_key("ANTHROPIC_API_KEY"):
            st.error("Anthropic API key is not set")
        elif test_anthropic_key():
            st.success("Anthropic API key is valid")
        else:
            st.error("Anthropic API key is invalid")


    supported_models = models.supported_models(has_api_key)
    current_model = (
        supported_models.index(config().model)
        if config().model in supported_models
        else 0
    )
    model = st.selectbox("LLM model", supported_models, current_model)

    if model != None:
        config().model = model

    efforts = models.REASONING_EFFORTS
    config().reasoning_effort = st.selectbox(
        "Reasoning effort",
        efforts,
        (
            efforts.index(config().reasoning_effort)
            if config().reasoning_effort in efforts
            else efforts.index(models.DEFAULT_REASONING_EFFORT)
        ),
        help="How much the LLM reasons before answering.  Higher is slower and costs more.",
    )

    config().zero_temp = st.toggle(
        "Use zero temperature for LLM",
        value=config().zero_temp,
        help="Ignored by models that don't support temperature (all current models).",
    )

    # config().debug = st.toggle("Show llm messages [debugging]", value=config().debug)

    # config().retries = int(st.number_input("Repair retries", value=config().retries))

    # if st.button("Reset Demo Files"):
    #     with st.spinner("Resetting demo files"):
    #         make_default_files()

    # with st.expander("Experimental Features"):
    #     config().x_no_right_panel = st.toggle(
    #         "Hide right panel", value=config().x_no_right_panel
    #     )

    #     config().x_no_image_cache = st.toggle(
    #         "Don't cache images", value=config().x_no_image_cache
    #     )

    #     config().x_lock_stops_updates = st.toggle(
    #         "Use the LLM to check for precondition changes",
    #         value=config().x_lock_stops_updates,
    #     )
    #     config().x_no_dfg_image_in_prompt = st.toggle(
    #         "Dont' send dataflow image in prompt",
    #         value=config().x_no_dfg_image_in_prompt,
    #     )
    #     config().x_trust_ama = st.toggle(
    #         "Trust AMA to provide correct completions", value=config().x_trust_ama
    #     )
    #     config().x_algorithm_phase = st.toggle(
    #         "Include algorithm phase", value=config().x_algorithm_phase
    #     )

    #     builders = config().get_build_passes_keys()
    #     config().builder = st.selectbox(
    #         "Builder", builders, index=builders.index(config().builder)
    #     )

    st.divider()

    st.toggle(
        "Use UI Version 2",
        value=st.session_state.ui_version == 2,
        key="ui_version_toggle_2",
        on_change=lambda: st.session_state.update(
            {"ui_version": 2 if st.session_state.ui_version_toggle_2 else 1}
        ),
        help="The new version includes an improved diagram editor with simpler interactions, but it is less tested.  The old version matches the paper and tutorial.  Turn off if you experience issues (and report them!).",
    )

    st.divider()

    if st.button("Done"):
        st.session_state.selected_node = None
        st_rerun()


    # # Read the commit SHA and build date from environment variables
    release = os.getenv("RELEASE_VERSION", "unknown")
    commit_sha = os.getenv("COMMIT_SHA", "unknown")[:7]
    build_date = os.getenv("BUILD_DATE", "unknown")

    st.caption(f"Flowco Release {release}, {commit_sha}, {build_date}")



@st.dialog("Data file", width="large")
def show_file(self, file_name: str):
    st.write(f"### {file_name}")
    df = pd.read_csv(file_name)
    st.dataframe(df)



@st.dialog("Confirm", width="small")
def confirm(message: str, on_confirm: Callable[[], None]):
    st.write(message)
    if st.button("OK"):
        on_confirm()
        st_rerun()


def inspect_node(node: Node):
    @st.dialog(node.pill, width="large")
    def show_node(node: Node):
        if node is not None and node.result is not None:
            if (
                node.result.result is not None
                and node.function_return_type is not None
                and not node.function_return_type.is_None_type()
            ):
                value = node.result.result.to_value()
                if type(value) in [np.ndarray, list, pd.Series]:
                    value = pd.DataFrame(value)
                if type(value) == pd.DataFrame:
                    st.dataframe(value, hide_index=True, height=400)
                elif type(value) == dict:
                    for k, v in list(value.items())[0:10]:
                        st.write(f"**{k}**:")
                        if type(v) in [np.ndarray, list, pd.Series]:
                            v = pd.DataFrame(v)
                        if type(v) == pd.DataFrame:
                            st.dataframe(v, hide_index=True, height=200)
                        elif type(v) == dict:
                            st.json(v)
                        elif type(v) == str:
                            if v.startswith("{" or v.startswith("[")):
                                st.json(v)
                            else:
                                st.code(v)
                        else:
                            st.code(v)
                    if len(value) > 10:
                        st.write(f"And {len(value)-10} more...")
                elif type(value) == str:
                    if value.startswith("{" or value.startswith("[")):
                        st.json(value)
                    else:
                        st.code(value)
                else:
                    st.code(value)
            elif node.result.output is not None:
                output = node.result.output
                if output is not None:
                    if output.output_type == OutputType.text:
                        st.text(f"```{output.data}\n```")
                    elif output.output_type == OutputType.image:
                        base64encoded = output.data.split(",", maxsplit=1)
                        image_data = base64encoded[0] + ";base64," + base64encoded[1]
                        st.image(image_data)

    show_node(node)
