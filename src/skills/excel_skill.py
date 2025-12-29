"""
Excel Skill

Skills for working with Excel files.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .base_skill import BaseSkill, SkillResult


class ExcelSkill(BaseSkill):
    """
    Skill for Excel file operations.

    Operations:
    - Read Excel files (xlsx, xls)
    - Write DataFrames to Excel
    - Read multiple sheets
    - Get workbook metadata
    - Format and style output
    """

    def __init__(self):
        super().__init__(
            name="Excel Skill",
            description="Read, write, and manipulate Excel files"
        )

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute an Excel operation."""
        operations = {
            "read": self.read,
            "write": self.write,
            "read_sheets": self.read_all_sheets,
            "info": self.get_info,
            "write_styled": self.write_styled,
        }

        if operation not in operations:
            return SkillResult(
                success=False,
                message=f"Unknown operation: {operation}",
                error=f"Available operations: {list(operations.keys())}"
            )

        try:
            return operations[operation](**kwargs)
        except Exception as e:
            return SkillResult(
                success=False,
                message=f"Operation '{operation}' failed",
                error=str(e)
            )

    def read(
        self,
        path: Union[str, Path],
        sheet_name: Union[str, int] = 0,
        header: int = 0,
        usecols: Optional[Union[str, List[str]]] = None,
        skiprows: Optional[int] = None,
        nrows: Optional[int] = None,
        **kwargs
    ) -> SkillResult:
        """
        Read an Excel file into a DataFrame.

        Args:
            path: Path to Excel file
            sheet_name: Sheet name or index
            header: Row number for headers
            usecols: Columns to read
            skiprows: Rows to skip
            nrows: Number of rows to read

        Returns:
            SkillResult with DataFrame
        """
        df = pd.read_excel(
            path,
            sheet_name=sheet_name,
            header=header,
            usecols=usecols,
            skiprows=skiprows,
            nrows=nrows,
            **kwargs
        )

        return SkillResult(
            success=True,
            message=f"Read {len(df)} rows from sheet '{sheet_name}'",
            data=df,
            metadata={
                "path": str(path),
                "sheet": str(sheet_name),
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def write(
        self,
        df: pd.DataFrame,
        path: Union[str, Path],
        sheet_name: str = "Sheet1",
        index: bool = False,
        **kwargs
    ) -> SkillResult:
        """
        Write a DataFrame to Excel.

        Args:
            df: DataFrame to write
            path: Output path
            sheet_name: Sheet name
            index: Include index column

        Returns:
            SkillResult with write status
        """
        df.to_excel(
            path,
            sheet_name=sheet_name,
            index=index,
            **kwargs
        )

        return SkillResult(
            success=True,
            message=f"Wrote {len(df)} rows to {path}",
            metadata={
                "path": str(path),
                "sheet": sheet_name,
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def read_all_sheets(
        self,
        path: Union[str, Path],
        **kwargs
    ) -> SkillResult:
        """
        Read all sheets from an Excel file.

        Args:
            path: Path to Excel file
            **kwargs: Arguments passed to pd.read_excel

        Returns:
            SkillResult with dict of DataFrames
        """
        sheets = pd.read_excel(path, sheet_name=None, **kwargs)

        metadata = {
            "path": str(path),
            "sheets": {
                name: {"rows": len(df), "columns": len(df.columns)}
                for name, df in sheets.items()
            }
        }

        return SkillResult(
            success=True,
            message=f"Read {len(sheets)} sheets from {path}",
            data=sheets,
            metadata=metadata
        )

    def get_info(
        self,
        path: Union[str, Path]
    ) -> SkillResult:
        """
        Get information about an Excel file.

        Args:
            path: Path to Excel file

        Returns:
            SkillResult with file info
        """
        import os
        from openpyxl import load_workbook

        file_size = os.path.getsize(path)

        # Load workbook to get metadata
        wb = load_workbook(path, read_only=True, data_only=True)

        sheet_info = {}
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            sheet_info[sheet_name] = {
                "max_row": ws.max_row,
                "max_column": ws.max_column,
            }

        wb.close()

        return SkillResult(
            success=True,
            message=f"Excel info for {path}",
            metadata={
                "path": str(path),
                "file_size_bytes": file_size,
                "file_size_mb": round(file_size / 1024 / 1024, 2),
                "sheet_count": len(sheet_info),
                "sheets": sheet_info
            }
        )

    def write_styled(
        self,
        df: pd.DataFrame,
        path: Union[str, Path],
        sheet_name: str = "Sheet1",
        header_color: str = "#4F81BD",
        alternate_rows: bool = True,
        auto_filter: bool = True,
        freeze_panes: bool = True
    ) -> SkillResult:
        """
        Write DataFrame to Excel with formatting.

        Args:
            df: DataFrame to write
            path: Output path
            sheet_name: Sheet name
            header_color: Header background color
            alternate_rows: Alternate row colors
            auto_filter: Enable auto-filter
            freeze_panes: Freeze header row

        Returns:
            SkillResult with write status
        """
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils.dataframe import dataframe_to_rows

        wb = Workbook()
        ws = wb.active
        ws.title = sheet_name

        # Write data
        for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
            for c_idx, value in enumerate(row, 1):
                cell = ws.cell(row=r_idx, column=c_idx, value=value)

                # Header styling
                if r_idx == 1:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(
                        start_color=header_color.replace("#", ""),
                        end_color=header_color.replace("#", ""),
                        fill_type="solid"
                    )
                    cell.alignment = Alignment(horizontal="center")
                # Alternate row colors
                elif alternate_rows and r_idx % 2 == 0:
                    cell.fill = PatternFill(
                        start_color="F2F2F2",
                        end_color="F2F2F2",
                        fill_type="solid"
                    )

        # Auto-fit column widths (approximate)
        for column_cells in ws.columns:
            max_length = 0
            column = column_cells[0].column_letter
            for cell in column_cells:
                try:
                    if cell.value:
                        max_length = max(max_length, len(str(cell.value)))
                except:
                    pass
            ws.column_dimensions[column].width = min(max_length + 2, 50)

        # Auto filter
        if auto_filter:
            ws.auto_filter.ref = ws.dimensions

        # Freeze panes
        if freeze_panes:
            ws.freeze_panes = "A2"

        wb.save(path)

        return SkillResult(
            success=True,
            message=f"Wrote styled Excel to {path}",
            metadata={
                "path": str(path),
                "sheet": sheet_name,
                "rows": len(df),
                "columns": len(df.columns),
                "styled": True
            }
        )

    def merge_sheets(
        self,
        dfs: Dict[str, pd.DataFrame],
        path: Union[str, Path]
    ) -> SkillResult:
        """
        Write multiple DataFrames to different sheets.

        Args:
            dfs: Dictionary of sheet_name -> DataFrame
            path: Output path

        Returns:
            SkillResult with write status
        """
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet_name, df in dfs.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)

        return SkillResult(
            success=True,
            message=f"Wrote {len(dfs)} sheets to {path}",
            metadata={
                "path": str(path),
                "sheets": {name: len(df) for name, df in dfs.items()}
            }
        )
