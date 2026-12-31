from formation_rag.chunking import OVERVIEW_ID, chunk_courses, split_text


def test_one_chunk_per_section_plus_overview(courses):
    # 10 courses x (1 facts chunk + 6 sections) + 1 overview
    assert len(chunk_courses(courses)) == 71


def test_every_chunk_carries_its_course(courses):
    for chunk in chunk_courses(courses):
        assert chunk.title in chunk.text
        assert chunk.course_id in chunk.text


def test_overview_lists_all_courses(courses):
    overview = next(c for c in chunk_courses(courses) if c.course_id == OVERVIEW_ID)
    assert all(course.id in overview.content for course in courses)


def test_short_text_is_not_split():
    assert split_text("Une phrase.", max_chars=50) == ["Une phrase."]


def test_long_text_is_split_with_overlap_and_without_loss():
    sentences = [f"Phrase numéro {i}." for i in range(20)]
    parts = split_text(" ".join(sentences), max_chars=100)
    assert all(len(part) <= 100 for part in parts)
    assert all(any(s in part for part in parts) for s in sentences)
    assert parts[1].startswith(parts[0].split("\n")[-1])
