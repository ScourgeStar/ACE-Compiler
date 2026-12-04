#ifndef ACE_TYPES_TD
#define ACE_TYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "ace/Dialect/ACE/ACEDialect.td"

class ACE_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<ACE_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def ACE_TileType : ACE_Type<"Tile", "tile"> {
  let summary = "ACE Palette 2 16x16 accumulator tile value (maps to LLVM x86_amx)";
  let parameters = (ins "unsigned":$rows, "unsigned":$colBytes, "Type":$elementType);
  let assemblyFormat = "`<` $rows `x` $colBytes `x` $elementType `>`";
}

#endif // ACE_TYPES_TD
