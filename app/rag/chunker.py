from typing import List

from langchain_core.documents import Document

from app.rag.parser import CODE_PIPELINE_VERSION, CodeParser

__all__ = ["CODE_PIPELINE_VERSION", "CodeChunker"]


class CodeChunker:
    def __init__(self):
        self.parser = CodeParser()

    def chunk_code(self, code: str, file_path: str = "") -> List[Document]:
        units = self.parser.parse(code, file_path)
        docs: List[Document] = []
        for unit in units:
            parent_label = f" (in {unit.parent})" if unit.parent else ""
            header = f"# {file_path}  [{unit.kind}: {unit.name}{parent_label}]"
            meta = {
                "file": file_path,
                "name": unit.name,
                "kind": unit.kind,
                "start_line": unit.start_line,
                "end_line": unit.end_line,
                "source_type": "code",
            }
            if unit.parent:
                meta["parent"] = unit.parent
            docs.append(Document(page_content=f"{header}\n\n{unit.source}", metadata=meta))
        return docs
