"""Column ops: select, drop, rename, move, sort, change dtypes, copy, combine, calculate."""

from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self, cast
lazy import ast

import pydantic
from pydantic import Field
lazy import pandas as pd
lazy import pyarrow as pa
lazy import pyarrow.compute as pc

from datacook.engine import categories
from datacook.engine.ops import base, expressions, series, values
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import Frame


class SelectColumns(base.Op):
    id = "select_columns"
    title = _("Select columns")
    description = _("Keep only the given columns, in the given order.")
    category = categories.COLUMNS
    icon = "mdi.table-column-plus-after"

    class Params(base.Params):
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return inputs[0][params.columns]

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        return f"{output} = {inputs[0]}[{base.literal(params.columns)}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id in bound
            and isinstance(value.slice, ast.List)
        ):
            return None
        try:
            columns = base.literal_value(value.slice)
        except ValueError:
            return None
        return base.Match(cls.Params(columns=columns), (value.value.id,), output)


class DropColumns(base.CallOp):
    id = "drop_columns"
    title = _("Drop columns")
    description = _("Remove columns.")
    category = categories.COLUMNS
    icon = "mdi.table-column-remove"
    method = "drop"

    class Params(base.Params):
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )


class RenameColumns(base.CallOp):
    id = "rename_columns"
    title = _("Rename columns")
    description = _("Rename columns (old name -> new name).")
    category = categories.COLUMNS
    icon = "mdi.cursor-text"
    method = "rename"

    class Params(base.Params):
        columns: dict[str, str] = Field(
            title=N_("New names"), min_length=1, json_schema_extra={"widget": "column_map"}
        )


class ChangeDtypes(base.CallOp):
    id = "astype"
    title = _("Change data type")
    description = _(
        "Convert columns to other data types (e.g. 'float32', 'int64[pyarrow]', 'category')."
    )
    category = categories.CONVERSION
    icon = "mdi.swap-horizontal"
    method = "astype"
    positional = ("dtype",)

    class Params(base.Params):
        dtype: dict[str, str] = Field(
            title=N_("Data types"), min_length=1, json_schema_extra={"widget": "column_map"}
        )


def _columns_field(title: str = N_("Columns"), min_length: int = 1) -> Any:
    return Field(title=title, min_length=min_length, json_schema_extra={"widget": "columns"})


def _is_frame_columns_drop(node: ast.expr, frame: str) -> ast.expr | None:
    """The argument of `frame.columns.drop(<arg>)`, else None."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "drop"
        and isinstance(attr := node.func.value, ast.Attribute)
        and attr.attr == "columns"
        and isinstance(attr.value, ast.Name)
        and attr.value.id == frame
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


class MoveColumns(base.Op):
    id = "move_columns"
    title = _("Move columns")
    description = _("Move columns to the front or the end; the other columns keep their order.")
    category = categories.COLUMNS
    icon = "mdi.table-column-plus-before"

    class Params(base.Params):
        columns: list[str] = _columns_field()
        position: Literal["first", "last"] = Field("first", title=N_("Position"))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        rest = list(frame.columns.drop(params.columns))
        order = [*params.columns, *rest] if params.position == "first" else [*rest, *params.columns]
        return frame[order]

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        moved = ", ".join(base.literal(c) for c in params.columns)
        rest = f"*{frame}.columns.drop({base.literal(params.columns)})"
        order = f"{moved}, {rest}" if params.position == "first" else f"{rest}, {moved}"
        return f"{output} = {frame}[[{order}]]"

    @classmethod
    def from_code(  # noqa: PLR0911
        cls, stmt: ast.stmt, bound: Mapping[str, Any]
    ) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id in bound
            and isinstance(value.slice, ast.List)
            and len(elts := value.slice.elts) > 1
        ):
            return None
        frame = value.value.id
        first, last = elts[0], elts[-1]
        if isinstance(last, ast.Starred):
            position, starred, named = "first", last, elts[:-1]
        elif isinstance(first, ast.Starred):
            position, starred, named = "last", first, elts[1:]
        else:
            return None
        dropped = _is_frame_columns_drop(starred.value, frame)
        if dropped is None or any(isinstance(e, ast.Starred) for e in named):
            return None
        try:
            columns = [base.literal_value(e) for e in named]
            if base.literal_value(dropped) != columns:
                return None
        except ValueError:
            return None
        params = cls.Params(columns=columns, position=position)
        return base.Match(params, (frame,), output)


class SortColumns(base.CallOp):
    id = "sort_columns"
    title = _("Sort columns")
    description = _("Order the columns by name.")
    category = categories.COLUMNS
    icon = "mdi.sort-alphabetical-ascending"
    method = "sort_index"
    fixed = MappingProxyType({"axis": "columns"})

    class Params(base.Params):
        ascending: bool = Field(True, title=N_("Ascending"))


class AddPrefix(base.CallOp):
    id = "add_prefix"
    title = _("Add prefix")
    description = _("Put a text in front of every column name.")
    category = categories.COLUMNS
    icon = "mdi.format-text-variant"
    method = "add_prefix"
    positional = ("prefix",)

    class Params(base.Params):
        prefix: str = Field(title=N_("Prefix"), min_length=1)


class AddSuffix(base.CallOp):
    id = "add_suffix"
    title = _("Add suffix")
    description = _("Append a text to every column name.")
    category = categories.COLUMNS
    icon = "mdi.format-text-variant-outline"
    method = "add_suffix"
    positional = ("suffix",)

    class Params(base.Params):
        suffix: str = Field(title=N_("Suffix"), min_length=1)


DTYPE_KINDS = ["number", "integer", "floating", "string", "bool", "datetime", "category"]
TEXT_DTYPES = frozenset({"string", "str", "string[pyarrow]"})
"""Names of text types; for pandas they mean only its own `StringDtype`."""
LARGE_TEXT = "large_string[pyarrow]"
ARROW_TEXT_CODE = "pd.ArrowDtype(pa.string())"
"""The readers' text type; no name stands for it (`"string[pyarrow]"` is pandas' own)."""


class SelectDtypes(base.CallOp):
    id = "select_dtypes"
    title = _("Select columns by type")
    description = _(
        "Keep only columns of the given types (e.g. 'number', 'string', 'datetime', 'bool',"
        " 'category') or drop them."
    )
    category = categories.COLUMNS
    icon = "mdi.table-column-plus-after"
    method = "select_dtypes"

    class Params(base.Params):
        include: list[str] | None = Field(None, title=N_("Include types"), examples=[DTYPE_KINDS])
        exclude: list[str] | None = Field(None, title=N_("Exclude types"), examples=[DTYPE_KINDS])

        @pydantic.model_validator(mode="after")
        def _one_given(self) -> Self:
            if not self.include and not self.exclude:
                msg = "include or exclude must name at least one type"
                raise ValueError(msg)
            return self

        @property
        def names_text(self) -> bool:
            return not TEXT_DTYPES.isdisjoint([*(self.include or ()), *(self.exclude or ())])

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, "import pyarrow as pa") if params.names_text else cls.imports

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        types: dict[str, list[Any]] = cls.call_args(params)[1]
        for names in types.values():
            if not TEXT_DTYPES.isdisjoint(names):
                names += [LARGE_TEXT, pd.ArrowDtype(pa.string())]
        return inputs[0].select_dtypes(**types)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        if not params.names_text:
            return super().to_code(params, inputs, output)
        parts = []
        for key, names in cls.call_args(params)[1].items():
            items = [base.literal(name) for name in names]
            if not TEXT_DTYPES.isdisjoint(names):
                items += [base.literal(LARGE_TEXT), ARROW_TEXT_CODE]
            parts.append(f"{key}=[{', '.join(items)}]")
        line = f"{output} = {inputs[0]}.select_dtypes({', '.join(parts)})"
        if len(line) <= base.LINE_LENGTH:
            return line
        inner = "".join(f"    {part},\n" for part in parts)
        return f"{output} = {inputs[0]}.select_dtypes(\n{inner})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        """The names without the types `to_code` adds to those of text columns.

        `select_dtypes(include=["string"])` alone does not select them: custom code.
        """
        assign = base.assignment(stmt)
        if assign is None or not (
            isinstance(call := assign[1], ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == cls.method
            and isinstance(frame := call.func.value, ast.Name)
        ):
            return None
        keywords = [
            ast.keyword(kw.arg, ast.List(kw.value.elts[:-2], ast.Load()))
            if isinstance(kw.value, ast.List)
            and kw.value.elts
            and ast.unparse(kw.value.elts[-1]) == ARROW_TEXT_CODE
            else kw
            for kw in call.keywords
        ]
        plain = ast.Assign(
            [ast.Name(assign[0], ast.Store())], ast.Call(call.func, call.args, keywords)
        )
        match = super().from_code(plain, bound)
        if match is None or not cast("SelectDtypes.Params", match.params).names_text:
            return match
        return series.confirm(cls, match.params, [frame.id], assign[0], stmt)


NULLABLE_ARROW_TYPES = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
    "float",
    "double",
    "string",
    "large_string",
)
"""Arrow types that pandas' `convert_dtypes(dtype_backend="numpy_nullable")` maps."""
_NULLABLE_ARROW_SET = frozenset(NULLABLE_ARROW_TYPES)
_NULLABLE_LOOP = (
    f"for {{position}}, {{column}} in {values.NUMBERED.format(var='{out}')}.items():\n"
    "    if not isinstance({column}.dtype, pd.ArrowDtype)"
    " or str({column}.dtype.pyarrow_dtype) in (\n"
    '        "int8", "int16", "int32", "int64",\n'
    '        "uint8", "uint16", "uint32", "uint64",\n'
    '        "bool", "float", "double", "string", "large_string",\n'
    "    ):\n"
    '        {out}.isetitem({position}, {column}.convert_dtypes(dtype_backend="numpy_nullable"))'
)


def _is_nullable_convertible(dtype: Any) -> bool:
    return not isinstance(dtype, pd.ArrowDtype) or str(dtype.pyarrow_dtype) in _NULLABLE_ARROW_SET


class ConvertDtypes(base.CallOp):
    id = "convert_dtypes"
    title = _("Infer data types")
    description = _(
        "Convert columns to the best fitting data type (e.g. text columns holding whole"
        " numbers to integers), arrow-backed by default."
    )
    category = categories.CONVERSION
    icon = "mdi.auto-fix"
    method = "convert_dtypes"
    always = ("dtype_backend",)

    class Params(base.Params):
        dtype_backend: Literal["pyarrow", "numpy_nullable"] = Field("pyarrow", title=N_("Backend"))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        source = inputs[0]
        if params.dtype_backend == "numpy_nullable":
            columns = {
                i: column.convert_dtypes(dtype_backend="numpy_nullable")
                for i, column in values.numbered(source).items()
                if _is_nullable_convertible(column.dtype)
            }
            converted = values.set_by_position(source, columns)
        else:
            converted = super().apply(params, *inputs)
        # Compare the source object columns by position, preserving the nullable Arrow
        # exceptions above. Reject rounding rather than silently changing an identifier.
        for position, dtype in enumerate(source.dtypes):
            if not pd.api.types.is_object_dtype(dtype):
                continue
            before = source.iloc[:, position].tolist()
            after = converted.iloc[:, position].tolist()
            for original, inferred in zip(before, after, strict=True):
                if (
                    pd.api.types.is_integer(original)
                    and abs(int(original)) > 2**53
                    and not (
                        (pd.api.types.is_integer(inferred) and int(inferred) == int(original))
                        or (pd.api.types.is_float(inferred) and float(inferred) == int(original))
                    )
                ):
                    msg = (
                        f"{source.columns[position]!r}: {original} would become {inferred}"
                        " when inferring data types"
                    )
                    raise base.OpError(msg)
        return converted

    @staticmethod
    def _locals(used: set[str]) -> tuple[str, str, str, str, str]:
        names = []
        for prefix in ("converted", "position", "original", "inferred", "column"):
            name = prefix
            counter = 2
            while name in used:
                name = f"{prefix}{counter}"
                counter += 1
            names.append(name)
            used.add(name)
        return names[0], names[1], names[2], names[3], names[4]

    @classmethod
    def to_code(
        cls,
        params: Params,
        inputs: Sequence[str],
        output: str,
        *,
        local_names: tuple[str, str, str, str, str] | None = None,
    ) -> str:
        source = inputs[0]
        converted, position, original, inferred, column = local_names or cls._locals({
            source,
            output,
        })
        if params.dtype_backend == "numpy_nullable":
            # Preserve #120: convert supported columns positionally and leave the other
            # Arrow extension types alone, in a temporary frame that is never exposed on error.
            loop = _NULLABLE_LOOP.format(out=converted, position=position, column=column)
            prefix = f"{converted} = {source}.copy(deep=False)\n{loop}"
        else:
            prefix = super().to_code(params, inputs, converted)
        return (
            f"{prefix}\n"
            f"for {position} in range({source}.shape[1]):\n"
            f"    if not pd.api.types.is_object_dtype({source}.dtypes.iloc[{position}]):\n"
            "        continue\n"
            f"    for {original}, {inferred} in zip({source}.iloc[:, {position}].tolist(), "
            f"{converted}.iloc[:, {position}].tolist(), strict=True):\n"
            f"        if pd.api.types.is_integer({original}) and abs(int({original})) > 2**53"
            " and not (\n"
            f"            (pd.api.types.is_integer({inferred}) and "
            f"int({inferred}) == int({original}))\n"
            f"            or (pd.api.types.is_float({inferred}) and "
            f"float({inferred}) == int({original}))\n"
            "        ):\n"
            f'            raise ValueError(f"{{{source}.columns[{position}]!r}}: '
            f"{{{original}}} would become "
            f'{{{inferred}}} when inferring data types")\n'
            f"{output} = {converted}"
        )

    @classmethod
    def to_code_block(
        cls, params: Params, inputs: Sequence[str], output: str, used: set[str]
    ) -> str:
        locals_ = cls._locals(used | set(inputs) | {output})
        used.update(locals_)
        return cls.to_code(params, inputs, output, local_names=locals_)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        found = super().from_code(stmt, bound)
        if found is None or cast("ConvertDtypes.Params", found.params).dtype_backend != "pyarrow":
            return None
        return found

    @classmethod
    def _guard_names(cls, loop: ast.stmt) -> tuple[str, str, str] | None:
        if (
            not isinstance(loop, ast.For)
            or not isinstance(loop.target, ast.Name)
            or len(loop.body) != 2  # noqa: PLR2004
            or not isinstance(inner := loop.body[1], ast.For)
            or not isinstance(inner.target, ast.Tuple)
            or len(inner.target.elts) != 2  # noqa: PLR2004
            or not isinstance(original := inner.target.elts[0], ast.Name)
            or not isinstance(inferred := inner.target.elts[1], ast.Name)
        ):
            return None
        return loop.target.id, original.id, inferred.id

    @classmethod
    def _copy_source(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> tuple[str, str] | None:
        match base.assignment(stmt):
            case (output, ast.Call(func=ast.Attribute(value=ast.Name(id=frame)))) if frame in bound:
                return output, frame
            case _:
                return None

    @classmethod
    def from_block(  # noqa: PLR0911
        cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]
    ) -> base.Match | None:
        if len(stmts) == 2:  # noqa: PLR2004
            # Keep recognising the unguarded #120 block exported by older versions.
            copy = cls._copy_source(stmts[0], bound)
            if copy is not None:
                output, frame = copy
                legacy = f"{output} = {frame}.copy(deep=False)\n" + _NULLABLE_LOOP.format(
                    out=output, position="i", column="column"
                )
                if base.same_block(stmts, legacy):
                    return base.Match(cls.Params(dtype_backend="numpy_nullable"), (frame,), output)
        if len(stmts) not in (3, 4):
            return super().from_block(stmts, bound)
        names = cls._guard_names(stmts[-2])
        last = base.assignment(stmts[-1])
        if names is None or last is None or not isinstance(last[1], ast.Name):
            return None
        position, original, inferred = names
        output, converted = last[0], last[1].id
        if len(stmts) == 4:  # noqa: PLR2004
            copy = cls._copy_source(stmts[0], bound)
            if copy is None or copy[0] != converted:
                return None
            match stmts[1]:
                case ast.For(target=ast.Tuple(elts=[ast.Name(id=pos), ast.Name(id=column)])) if (
                    pos == position
                ):
                    pass
                case _:
                    return None
            params = cls.Params(dtype_backend="numpy_nullable")
            inputs = (copy[1],)
            locals_ = (converted, position, original, inferred, column)
        else:
            first = cls.from_code(stmts[0], bound)
            if first is None or first.output != converted:
                return None
            params = cast("ConvertDtypes.Params", first.params)
            inputs = first.inputs
            locals_ = (
                converted,
                position,
                original,
                inferred,
                cls._locals(set(bound) | {output, converted, position, original, inferred})[-1],
            )
        if len(set(locals_)) != len(locals_) or set(locals_) & (set(bound) | {output}):
            return None
        if not base.same_block(stmts, cls.to_code(params, inputs, output, local_names=locals_)):
            return None
        return base.Match(params, inputs, output)


class Downcast(base.Op):
    id = "downcast"
    column_kinds = ("number",)
    title = _("Downcast numbers")
    description = _("Store numeric columns in the smallest data type that holds their values.")
    category = categories.CONVERSION
    icon = "mdi.arrow-collapse-down"

    class Params(base.Params):
        columns: list[str] = _columns_field()
        downcast: Literal["integer", "signed", "unsigned", "float"] = Field(
            "integer", title=N_("Target type")
        )

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        if params.downcast == "float":
            part = frame[params.columns].apply(pd.to_numeric, downcast="float")
        else:
            part = frame[params.columns].apply(
                lambda s: (
                    pd.to_numeric(s, downcast=params.downcast)
                    if (n := pd.to_numeric(s)).dropna().eq(n.dropna().round()).all()
                    else n
                )
            )
        return base.assign_columns(frame, part)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        part = f"{frame}[{base.literal(params.columns)}]"
        if params.downcast == "float":
            call = f'{part}.apply(pd.to_numeric, downcast="float")'
        else:
            call = (
                f"{part}.apply(\n"
                f"    lambda s: pd.to_numeric(s, downcast={base.literal(params.downcast)})\n"
                f"    if (n := pd.to_numeric(s)).dropna().eq(n.dropna().round()).all()\n"
                f"    else n\n"
                f")"
            )
        if base.SELF in params.columns:
            return base.assign_frame_block(frame, output, params.columns, call)
        return f"{output} = {frame}.assign(**{call})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        target = base.assign_target(value, bound)
        if target is None:
            return None
        frame, kw = target
        call = kw.value
        if not (
            kw.arg is None
            and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "apply"
            and isinstance(sub := call.func.value, ast.Subscript)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == frame
            and len(call.args) == 1
        ):
            return None
        downcast_expr: ast.expr | None = None
        if base.dotted_name(call.args[0]) == "pd.to_numeric" and [k.arg for k in call.keywords] == [
            "downcast"
        ]:
            downcast_expr = call.keywords[0].value
        elif (
            not call.keywords
            and isinstance(lam := call.args[0], ast.Lambda)
            and isinstance(lam.body, ast.IfExp)
            and isinstance(inner := lam.body.body, ast.Call)
            and base.dotted_name(inner.func) == "pd.to_numeric"
            and [k.arg for k in inner.keywords] == ["downcast"]
        ):
            downcast_expr = inner.keywords[0].value
        if downcast_expr is None:
            return None
        try:
            columns = base.literal_value(sub.slice)
            downcast = base.literal_value(downcast_expr)
        except ValueError:
            return None
        params = cls.Params(columns=columns, downcast=downcast)
        return series.confirm(cls, params, [frame], output, stmt)


class DuplicateColumns(base.Op):
    id = "duplicate_columns"
    title = _("Duplicate columns")
    description = _("Add copies of columns (name + suffix) at the end.")
    category = categories.COLUMNS
    icon = "mdi.content-copy"

    class Params(base.Params):
        columns: list[str] = _columns_field()
        suffix: str = Field("_copy", title=N_("Suffix"), min_length=1)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        base.check_unique(frame, params.columns)
        return base.assign_columns(frame, frame[params.columns].add_suffix(params.suffix))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        part = f"{frame}[{base.literal(params.columns)}].add_suffix({base.literal(params.suffix)})"
        names = [f"{c}{params.suffix}" for c in params.columns]
        if base.SELF in names:
            return base.assign_frame_block(frame, output, names, part)
        return f"{output} = {frame}.assign(**{part})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        target = base.assign_target(value, bound)
        if target is None:
            return None
        frame, kw = target
        call = kw.value
        if not (
            kw.arg is None
            and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_suffix"
            and isinstance(sub := call.func.value, ast.Subscript)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == frame
            and len(call.args) == 1
            and not call.keywords
        ):
            return None
        try:
            columns = base.literal_value(sub.slice)
            suffix = base.literal_value(call.args[0])
        except ValueError:
            return None
        return base.Match(cls.Params(columns=columns, suffix=suffix), (frame,), output)


STRING_DTYPE = "string"
"""pandas 3 default string dtype (arrow-backed, missing = NA)."""


class CombineColumns(base.Op):
    """Arrow's `binary_join_element_wise` on the columns as text.

    One pass over Arrow buffers: `Series.str.cat` boxed every value as a Python string.
    """

    id = "combine_columns"
    column_menu = False
    title = _("Combine columns")
    description = _("Join the values of several columns as text into a new column.")
    category = categories.COLUMNS
    icon = "mdi.table-merge-cells"
    imports = ("import pandas as pd", "import pyarrow as pa", "import pyarrow.compute as pc")

    class Params(base.Params):
        columns: list[str] = _columns_field(min_length=2)
        name: str = Field(title=N_("New column"), min_length=1)
        sep: str = Field(" ", title=N_("Separator"))
        na_rep: str | None = Field("", title=N_("Missing values as (empty: result missing)"))

    @classmethod
    def _join_kwargs(cls, params: Params) -> dict[str, Any]:
        """Missing values: replaced by `na_rep`, or (None) a missing result."""
        if params.na_rep is None:
            return {}
        return {"null_handling": "replace", "null_replacement": params.na_rep}

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        arrays = [pa.array(frame[c].astype(STRING_DTYPE)) for c in params.columns]
        sep = pa.scalar(params.sep, pa.large_string())  # pandas strings are large_string
        join = pc.binary_join_element_wise  # ty: ignore[missing-attribute]
        joined = join(*arrays, sep, **cls._join_kwargs(params))
        return base.assign_columns(frame, {params.name: pd.array(joined, dtype=STRING_DTYPE)})

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        dtype = base.literal(STRING_DTYPE)
        args = [
            *(f"pa.array({frame}[{base.literal(c)}].astype({dtype}))" for c in params.columns),
            f"pa.scalar({base.literal(params.sep)}, pa.large_string())",
            *(f"{k}={base.literal(v)}" for k, v in cls._join_kwargs(params).items()),
        ]
        inner = "".join(f"        {arg},\n" for arg in args)
        expr = f"pd.array(\n    pc.binary_join_element_wise(\n{inner}    ),\n    dtype={dtype},\n)"
        return series.assign_code(frame, output, {params.name: expr})

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        target = base.assign_target(value, bound)
        if target is None:
            return None
        frame, kw = target
        found = base.assign_item(kw)
        if found is None:
            return None
        name, call = found
        match call:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="pd"), attr="array"),
                args=[ast.Call(args=[*arrays, sep], keywords=keywords) as join],
            ) if base.dotted_name(join.func) == "pc.binary_join_element_wise":
                pass
            case _:
                return None
        if any(k.arg is None for k in keywords):  # `**kwargs`: user code
            return None
        columns = [c for node in arrays if (c := _string_array_column(node, frame)) is not None]
        match sep:
            case ast.Call(args=[ast.Constant(value=str() as sep_value), _]):
                pass
            case _:
                return None
        try:
            kwargs = {k.arg: base.literal_value(k.value) for k in keywords if k.arg}
        except ValueError:
            return None
        if len(columns) != len(arrays) or set(kwargs) - {"null_replacement", "null_handling"}:
            return None
        na_rep = kwargs.get("null_replacement")
        if not (na_rep is None or isinstance(na_rep, str)):
            return None
        params = cls.Params(columns=columns, name=name, sep=sep_value, na_rep=na_rep)
        return series.confirm(cls, params, [frame], output, stmt)


def _string_array_column(node: ast.expr, frame: str) -> str | None:
    """`"a"` for `pa.array(frame["a"].astype("string"))`."""
    match node:
        case ast.Call(
            func=ast.Attribute(value=ast.Name(id="pa"), attr="array"),
            args=[
                ast.Call(
                    func=ast.Attribute(
                        value=ast.Subscript(
                            value=ast.Name(id=var), slice=ast.Constant(value=str() as column)
                        ),
                        attr="astype",
                    ),
                    args=[ast.Constant(value=dtype)],
                    keywords=[],
                )
            ],
            keywords=[],
        ) if var == frame and dtype == STRING_DTYPE:
            return column
    return None


class CalculateColumns(base.CallOp):
    id = "calculate_columns"
    title = _("Calculate columns")
    description = _(
        "Add or overwrite columns with formulas, one per line, e.g. 'total = price * amount'"
        " (pandas eval syntax)."
    )
    category = categories.COLUMNS
    icon = "mdi.calculator-variant-outline"
    method = "eval"
    expression_param = "expr"
    positional = ("expr",)

    class Params(base.Params):
        expr: str = Field(title=N_("Formulas"), min_length=1, examples=["total = price * amount"])

        @pydantic.field_validator("expr")
        @classmethod
        def _is_assignment(cls, value: str) -> str:
            if "=" not in value:
                msg = "each line must assign a column: 'name = expression'"
                raise ValueError(msg)
            return value

        @pydantic.field_validator("expr")
        @classmethod
        def _only_table_values(cls, value: str) -> str:
            expressions.check(value)
            return value

    @classmethod
    def params_from_call(cls, args: list[Any], kwargs: dict[str, Any]) -> base.Params | None:
        if not expressions.is_safe(args[0] if args else kwargs.get("expr")):
            return None  # more than formulas on the table: kept as custom code
        return super().params_from_call(args, kwargs)

    @classmethod
    def apply_kwargs(cls, params: Params) -> dict[str, Any]:
        return expressions.empty_scope()

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        try:
            return super().apply(params, *inputs)
        except NotImplementedError as e:
            if (hint := expressions.arrow_mod_hint(e)) is not None:
                raise base.OpError(hint) from e
            raise
