"""Imported pandas readers preserve the original omitted backend semantics."""

import pandas as pd
import pytest

from datacook.engine import Session
from datacook.engine.ops import columns, sources


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
def test_csv_import_backend(tmp_path, backend) -> None:
    path = tmp_path / "m.csv"
    pd.DataFrame({"name": ["ann", "bob", "cid"], "status": ["open", None, "closed"]}).to_csv(
        path, index=False
    )
    suffix = "" if backend is None else f", dtype_backend={backend!r}"
    script = (
        f"import pandas as pd\n\ndf = pd.read_csv({str(path)!r}{suffix})\n\n"
        'df = df[df["status"] != "closed"]\n'
    )
    ns = {}
    exec(script, ns)
    with Session() as session:
        nodes = session.import_script(script)
        assert [n.record.op_id for n in nodes] == ["read_csv", "filter_compare"]
        pd.testing.assert_frame_equal(session.materialize(nodes[-1].id), ns["df"])
        exported = session.code()
        assert ("dtype_backend=" in exported) == (backend is not None)
        with Session() as replay:
            other = replay.import_script(exported)
            pd.testing.assert_frame_equal(replay.materialize(other[-1].id), ns["df"])


def test_new_reader_and_convert_preserve_app_defaults() -> None:
    assert sources.ReadCsv.Params(path="x.csv").dtype_backend == "pyarrow"
    assert columns.ConvertDtypes.Params().dtype_backend == "pyarrow"


def test_import_convert_dtypes_defaults_to_pandas(tmp_path) -> None:
    path = tmp_path / "m.csv"
    pd.DataFrame({"x": [1, None, 2]}).to_csv(path, index=False)
    script = f"import pandas as pd\n\ndf = pd.read_csv({str(path)!r})\n\ndf = df.convert_dtypes()\n"
    ns = {}
    exec(script, ns)
    with Session() as session:
        nodes = session.import_script(script)
        assert [n.record.op_id for n in nodes] == ["read_csv", "convert_dtypes"]
        pd.testing.assert_frame_equal(session.materialize(nodes[-1].id), ns["df"])


@pytest.mark.parametrize("fmt", ["parquet", "feather", "json", "excel"])
def test_other_reader_default(tmp_path, fmt) -> None:
    data = pd.DataFrame({"x": [1, None, 3], "s": ["open", None, "closed"]})
    path = tmp_path / ("m.xlsx" if fmt == "excel" else f"m.{fmt}")
    getattr(data, f"to_{fmt}")(path)
    expected = getattr(pd, f"read_{fmt}")(path)
    script = f"import pandas as pd\n\ndf = pd.read_{fmt}({str(path)!r})\n"
    with Session() as session:
        nodes = session.import_script(script)
        assert nodes[-1].record.op_id == f"read_{fmt}"
        pd.testing.assert_frame_equal(session.materialize(nodes[-1].id), expected)
        assert "dtype_backend=" not in session.code()
        with Session() as replay:
            new = replay.import_script(session.code())
            pd.testing.assert_frame_equal(replay.materialize(new[-1].id), expected)


def test_csv_default_preview(tmp_path) -> None:
    path = tmp_path / "m.csv"
    path.write_text("x,s\n1,open\n2,\n3,closed\n", encoding="utf-8")
    params = sources.ReadCsv.Params(path=str(path), dtype_backend=None)
    expected = pd.read_csv(path).head(2)
    preview = sources.ReadCsv.apply_head(params, 2)
    assert preview is not None
    pd.testing.assert_frame_equal(preview, expected)


def test_clipboard_omitted_backend_without_clipboard(monkeypatch) -> None:
    import ast

    calls = []

    def read_clipboard(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"x": [1, None]})

    monkeypatch.setattr(pd, "read_clipboard", read_clipboard)
    match = sources.ReadClipboard.from_code(ast.parse("df = pd.read_clipboard()").body[0], {})
    assert match is not None
    sources.ReadClipboard.apply(match.params)
    assert calls == [{}]
    assert sources.ReadClipboard.to_code(match.params, [], "df") == "df = pd.read_clipboard()"


def test_explicit_none_is_not_default() -> None:
    import ast

    assert (
        sources.ReadCsv.from_code(
            ast.parse('df = pd.read_csv("m.csv", dtype_backend=None)').body[0], {}
        )
        is None
    )


def test_sqlite_default_roundtrip(tmp_path) -> None:
    import ast
    import sqlite3

    path = tmp_path / "data.sqlite"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE data (x INTEGER, s TEXT)")
        con.executemany("INSERT INTO data VALUES (?, ?)", [(1, "open"), (2, None)])
        expected = pd.read_sql_query("SELECT * FROM data", con)
    params = sources.ReadSqlite.Params(
        path=str(path), query="SELECT * FROM data", dtype_backend=None
    )
    generated = sources.ReadSqlite.to_code(params, [], "df")
    assert "dtype_backend=" not in generated
    match = sources.ReadSqlite.from_code(ast.parse(generated).body[0], {})
    assert match is not None
    assert isinstance(match.params, sources.ReadSqlite.Params)
    assert match.params == params
    pd.testing.assert_frame_equal(sources.ReadSqlite.apply(match.params), expected)


def test_vega_convert_default_is_numpy_nullable() -> None:
    import ast

    match = sources.ReadVegaDataset.from_code(
        ast.parse('df = vega_datasets.data("cars").convert_dtypes()').body[0], {}
    )
    assert match is not None
    assert isinstance(match.params, sources.ReadVegaDataset.Params)
    assert match.params.dtype_backend == "numpy_nullable"
    assert sources.ReadVegaDataset.Params().dtype_backend == "pyarrow"


def test_project_roundtrip_preserves_omitted_backend(tmp_path) -> None:
    from datacook.engine import project

    path = tmp_path / "m.csv"
    path.write_text("name,status\nann,open\nbob,\ncid,closed\n", encoding="utf-8")
    with Session() as session:
        session.import_script(f"import pandas as pd\n\ndf = pd.read_csv({str(path)!r})\n")
        saved = project.to_dict(session)
        assert saved["nodes"][0]["params"]["dtype_backend"] is None
        with Session() as replay:
            project.from_dict(replay, saved)
            node = replay.nodes()[0]
            pd.testing.assert_frame_equal(replay.materialize(node.id), pd.read_csv(path))


def test_explicit_arrow_convert_retained() -> None:
    import ast

    match = columns.ConvertDtypes.from_code(
        ast.parse('df = df.convert_dtypes(dtype_backend="pyarrow")').body[0], {"df": object()}
    )
    assert match is not None
    assert isinstance(match.params, columns.ConvertDtypes.Params)
    assert match.params.dtype_backend == "pyarrow"
