import pytest

from research_agent.word import word_requested


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("把刚才的内容导出为.docx", True),
        ("我想要一份 Word 格式的总结", True),
        ("格式：Word", True),
        ("请以 Word 文档的形式输出", True),
        ("Export the findings as a Word document.", True),
        ("Word 文档？", False),
        ("如何生成 Word 文档？", False),
        ("生成 Word 文档的代码怎么写？", False),
        ("这是一份 Word 文档，给我总结一下。", False),
        ("给我总结这份 Word 文档", False),
        ("请给我一个 Word2Vec 示例", False),
        ("请给我一个 python-docx 示例", False),
        ("不要导出 Word 文件，直接在对话里回答。", False),
        ("请解释这段提示词：“请生成 Word 文档”。", False),
        ("> 生成 Word 文档\n请解释上一行是什么意思。", False),
    ],
)
def test_word_export_requires_an_explicit_request(prompt, expected):
    assert word_requested(prompt) == expected
