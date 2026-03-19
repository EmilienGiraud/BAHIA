class AuthorRegistry:
    def __init__(self):
        self._all_authors = {}

    def add_author(self, fullname: str, institution: str):
        key = fullname.lower().replace(" ", "")
        author = self._all_authors.get(key)
        if author is None:
            author_id = self._genid()
            self._all_authors[key] = {
                "id": author_id,
                "fullname": fullname,
                "institution": institution,
            }
            return author_id

        author_id = author["id"]
        if institution and not author["institution"]:
            author["institution"] = institution
        return author_id

    def _genid(self):
        return len(self._all_authors) + 1

    def get_authors(self):
        return {
            author["id"]: {
                "fullname": author["fullname"],
                "firstname": author["fullname"].split(" ")[0],
                "lastname": " ".join(author["fullname"].split(" ")[1:]),
                "institution": author["institution"],
            }
            for author in self._all_authors.values()
        }


AuthorsManager = AuthorRegistry
