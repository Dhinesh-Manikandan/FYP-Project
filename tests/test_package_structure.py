from importlib import import_module


def test_project_packages_are_importable():
    package_names = (
        "multirag",
        "multirag.accounting",
        "multirag.conversation",
        "multirag.data",
        "multirag.entities",
        "multirag.generation",
        "multirag.pipeline",
        "multirag.privacy",
        "multirag.retrieval",
    )

    for package_name in package_names:
        assert import_module(package_name)
