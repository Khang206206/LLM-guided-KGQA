from kgqa.planner.llm import parse_subquestions


def test_parse_json_list():
    reply = 'Sure!\n["Which actors starred in X?", "Which films did they star in?"]'
    assert parse_subquestions(reply) == ["Which actors starred in X?", "Which films did they star in?"]


def test_parse_numbered_fallback():
    reply = "1. Who directed X?\n2) What language is it in?\nDone."
    assert parse_subquestions(reply) == ["Who directed X?", "What language is it in?"]
