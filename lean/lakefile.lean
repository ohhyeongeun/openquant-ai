import Lake
open Lake DSL

package «openquant_verify» where
  version := v!"0.1.0"

@[default_target]
lean_lib «OpenQuantVerify» where
  srcDir := "."

lean_exe «openquant_verify» where
  root := `Main
