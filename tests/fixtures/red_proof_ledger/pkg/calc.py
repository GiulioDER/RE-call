"""A tiny module that the red proof runner mutates in its own tests."""


def add(a, b):
    return a + b


def describe(n):
    return f"n={n}"


def scale(n, factor=2):
    return n * factor


def make_resource():
    return {"ready": True}


def codec_name():
    return "json"


def pause_seconds():
    return 0
