"""The clause x task coverage matrix (SPEC.md section 8.4)."""

import csv

from gate import coverage

V1 = ["3", "4", "7", "10", "20", "23", "25", "28", "29", "31", "43", "50", "58", "63", "67", "75", "76", "78",
      "81", "84", "88", "89", "91", "92", "96", "104", "107", "109", "112", "113"]  # PREREG.md section 3


def test_every_testable_clause_has_a_rule():
    clauses, covered = coverage.clause_matrix()
    testable = {c["clause_id"] for c in clauses if c["testable"] == "y"}
    assert len(clauses) == 50 and len(testable) == 40
    assert testable == set(covered) == set(coverage.RULES)


def test_the_uncovered_clauses():
    _, covered = coverage.clause_matrix()
    assert [c for c, hit in covered.items() if not hit] == ["C07", "C34"]


def test_edit_clauses_use_the_edit_task_lists_and_the_v1_draw_is_unchanged():
    _, covered = coverage.clause_matrix()
    edits = coverage.edit_tasks()
    for clause, edit in (("C28", "E2"), ("C37", "E1"), ("C45", "E3"), ("C50", "E4")):
        assert covered[clause] == sorted(edits[edit]["train"] + edits[edit]["test"], key=int)
    assert coverage.pick_v1() == V1


def test_the_matrix_file_has_a_row_per_clause_and_a_column_per_task(tmp_path):
    path = tmp_path / "m.csv"
    assert coverage.write_matrix(path) == ["C07", "C34"]
    rows = list(csv.reader(path.open()))
    header, body = rows[0], rows[1:]
    assert len(body) == 50 and len(header) == 7 + 114
    assert sum(h.startswith("test_") for h in header) == 40
    background = [r for r in body if r[2] == "n"]
    assert len(background) == 10 and all(set(r[7:]) == {""} for r in background)
