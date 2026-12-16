"""Compatibility launcher for the pipeline-based FaithfulMed workbench."""

from pipeline.ui import create_demo


if __name__ == "__main__":
    from pipeline.ui import APP_THEME, CUSTOM_CSS

    create_demo().launch(
        server_name="127.0.0.1",
        inbrowser=True,
        show_error=True,
        theme=APP_THEME,
        css=CUSTOM_CSS,
    )
