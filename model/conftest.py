# test_golden_engine.py and test_golden_w8a8.py are self-checking scripts (run as `python3 model/<file>`, as CI does);
# they call sys.exit at import, so pytest must not collect them.
collect_ignore = ["test_golden_engine.py", "test_golden_w8a8.py"]
