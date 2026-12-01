-- Keep a readable method-name column and make numerical columns compact in PDF.
function Table(tbl)
  if #tbl.colspecs == 7 then
    tbl.colspecs[1][2] = 0.31
    for index = 2, 7 do
      tbl.colspecs[index][2] = 0.115
      tbl.colspecs[index][1] = pandoc.AlignRight
    end
  elseif #tbl.colspecs == 4 then
    for index, width in ipairs({0.14, 0.34, 0.32, 0.20}) do
      tbl.colspecs[index][2] = width
    end
  end
  return tbl
end
