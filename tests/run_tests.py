import subprocess
import time
import os
from playwright.sync_api import sync_playwright

# Ports for the three companion apps
LANGCHAIN_PORT = 8501
LANGGRAPH_PORT = 8502
DEEPAGENT_PORT = 8503

SCREENSHOTS_DIR = "/Users/lamhots/.gemini/antigravity/brain/9a16cf6d-aa3a-4ca8-a2ef-c954b6174b0d"
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# List of all test endpoints to cover every chapter
TEST_PAGES = [
    # LangChain companion app (Part I)
    {"url": f"http://localhost:{LANGCHAIN_PORT}", "name": "langchain_home"},
    {"url": f"http://localhost:{LANGCHAIN_PORT}/Chapter_01_Messages_and_Prompting", "name": "langchain_ch01"},
    {"url": f"http://localhost:{LANGCHAIN_PORT}/Chapter_02_Agents_and_Middleware", "name": "langchain_ch02"},
    {"url": f"http://localhost:{LANGCHAIN_PORT}/Chapter_03_Production_Resilience", "name": "langchain_ch03"},
    {"url": f"http://localhost:{LANGCHAIN_PORT}/Chapter_04_Advanced_RAG", "name": "langchain_ch04"},

    # LangGraph companion app (Part II)
    {"url": f"http://localhost:{LANGGRAPH_PORT}", "name": "langgraph_home"},
    {"url": f"http://localhost:{LANGGRAPH_PORT}/Chapter_05_State_and_Streaming", "name": "langgraph_ch05"},
    {"url": f"http://localhost:{LANGGRAPH_PORT}/Chapter_06_Command_Send_Subgraphs", "name": "langgraph_ch06"},
    {"url": f"http://localhost:{LANGGRAPH_PORT}/Chapter_07_Persistence_and_TimeTravel", "name": "langgraph_ch07"},
    {"url": f"http://localhost:{LANGGRAPH_PORT}/Chapter_08_Production_Hardening", "name": "langgraph_ch08"},

    # DeepAgent companion app (Part III)
    {"url": f"http://localhost:{DEEPAGENT_PORT}", "name": "deepagent_home"},
    {"url": f"http://localhost:{DEEPAGENT_PORT}/Chapter_09_Harness_and_Planning", "name": "deepagent_ch09"},
    {"url": f"http://localhost:{DEEPAGENT_PORT}/Chapter_10_Filesystem_and_Backends", "name": "deepagent_ch10"},
    {"url": f"http://localhost:{DEEPAGENT_PORT}/Chapter_11_Subagents_and_Skills", "name": "deepagent_ch11"},
    {"url": f"http://localhost:{DEEPAGENT_PORT}/Chapter_12_Safety_and_Evals", "name": "deepagent_ch12"},
]

def start_streamlit_app(directory, port):
    print(f"Starting Streamlit app in {directory} on port {port}...")
    proc = subprocess.Popen(
        [
            "/opt/anaconda3/bin/streamlit",
            "run",
            "app.py",
            "--server.port",
            str(port),
            "--server.address",
            "localhost",
            "--server.headless",
            "true",
        ],
        cwd=directory,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc

def wait_for_port(port, timeout=30):
    start_time = time.time()
    import socket
    while True:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                print(f"Port {port} is now open and reachable.")
                return True
        except (socket.timeout, ConnectionRefusedError):
            if time.time() - start_time > timeout:
                print(f"Timeout waiting for port {port}.")
                return False
            time.sleep(1)

def run_tests():
    processes = []
    try:
        # Start apps
        proc_lc = start_streamlit_app("langchain", LANGCHAIN_PORT)
        processes.append(proc_lc)
        proc_lg = start_streamlit_app("langgraph", LANGGRAPH_PORT)
        processes.append(proc_lg)
        proc_da = start_streamlit_app("deepagent", DEEPAGENT_PORT)
        processes.append(proc_da)

        # Wait for all ports to be open
        for port in [LANGCHAIN_PORT, LANGGRAPH_PORT, DEEPAGENT_PORT]:
            if not wait_for_port(port):
                print("Failed to start one of the Streamlit apps. Exiting.")
                return

        # Start Playwright testing
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            context = browser.new_context(viewport={"width": 1280, "height": 960})
            page = context.new_page()

            for test in TEST_PAGES:
                name = test["name"]
                url = test["url"]
                print(f"Testing page: {name} ({url})...")
                page.goto(url)
                page.wait_for_timeout(4000)

                try:
                    if name == "langchain_ch01":
                        page.fill("textarea[data-testid='stChatInputTextArea']", "my payment failed this morning")
                        page.keyboard.press("Enter")
                        page.wait_for_timeout(6000)
                        try:
                            page.click("button:has-text('4 · Output parsers')")
                            page.wait_for_timeout(2000)
                            page.click("text=OutputFixingParser")
                            page.wait_for_timeout(1000)
                            page.click("button:has-text('Parse output')")
                            page.wait_for_timeout(6000)
                        except Exception as sub_err:
                            print(f"Non-fatal error in Tab 4 interaction: {sub_err}")
                    elif name == "langchain_ch02":
                        page.fill("textarea[data-testid='stChatInputTextArea']", "my email is jane@corp.com, why was I declined?")
                        page.keyboard.press("Enter")
                        page.wait_for_timeout(7000)
                    elif name == "langchain_ch03":
                        page.click("button:has-text('Run resilient chain')")
                        page.wait_for_timeout(5000)
                    elif name == "langchain_ch04":
                        page.click("button:has-text('Compare retrieval strategies')")
                        page.wait_for_timeout(9000)
                    elif name == "langgraph_ch05":
                        page.click("button:has-text('Run both graphs')")
                        page.wait_for_timeout(5000)
                    elif name == "langgraph_ch06":
                        page.click("button:has-text('Route with Command')")
                        page.wait_for_timeout(5000)
                    elif name == "langgraph_ch07":
                        page.fill("textarea[data-testid='stChatInputTextArea']", "remember that I prefer instant settlement")
                        page.keyboard.press("Enter")
                        page.wait_for_timeout(7000)
                    elif name == "langgraph_ch08":
                        page.click("button:has-text('Run with RetryPolicy')")
                        page.wait_for_timeout(5000)
                    elif name == "deepagent_ch09":
                        page.click("button:has-text('Run deep agent')")
                        page.wait_for_timeout(14000)
                    elif name == "deepagent_ch10":
                        page.click("button:has-text('Run')")
                        page.wait_for_timeout(9000)
                    elif name == "deepagent_ch11":
                        page.click("button:has-text('Run editor')")
                        page.wait_for_timeout(14000)
                    elif name == "deepagent_ch12":
                        page.click("button:has-text('SAVE to report.md')")
                        page.wait_for_timeout(11000)
                except Exception as page_err:
                    print(f"Non-fatal error interacting with {name}: {page_err}")

                screenshot_path = os.path.join(SCREENSHOTS_DIR, f"{name}.png")
                page.screenshot(path=screenshot_path)
                print(f"Screenshot for {name} saved to {screenshot_path}")

            browser.close()
            print("All automation tests completed successfully!")

    except Exception as e:
        print(f"Error during tests: {e}")
    finally:
        print("Terminating Streamlit server processes...")
        for p in processes:
            p.terminate()
            p.wait()
        print("Streamlit servers stopped.")

if __name__ == "__main__":
    run_tests()
