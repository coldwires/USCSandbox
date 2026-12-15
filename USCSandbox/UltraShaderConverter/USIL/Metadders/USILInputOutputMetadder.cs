using AssetRipper.Export.Modules.Shaders.UltraShaderConverter.UShader.DirectX;
using AssetRipper.Export.Modules.Shaders.UltraShaderConverter.UShader.Function;
using USCSandbox.Processor;

namespace AssetRipper.Export.Modules.Shaders.UltraShaderConverter.USIL.Metadders
{
    public class USILInputOutputMetadder : IUSILOptimizer
    {
        public bool Run(UShaderProgram shader, ShaderParams shaderParams)
        {
            SplitPackedOutputWrites(shader);
            List<USILInstruction> instructions = shader.instructions;
            foreach (USILInstruction instruction in instructions)
            {
                if (instruction.destOperand != null)
                {
                    UseMetadata(instruction.destOperand, shader);
                }
                foreach (USILOperand operand in instruction.srcOperands)
                {
                    UseMetadata(operand, shader);
                }
            }
            return true; // any changes made?
        }

        private static void UseMetadata(USILOperand operand, UShaderProgram shader)
        {
            if (operand.operandType == USILOperandType.InputRegister && SplitPackedInputRead(operand, shader))
            {
                return;
            }
            if (operand.operandType == USILOperandType.InputRegister)
            {
                int searchMask = operand.mask.Length != 0 ? 1 << operand.mask[0] : 0;
                USILInputOutput input = shader.inputs.First(
                    i => i.register == operand.registerIndex && (searchMask & i.mask) == searchMask
                );

                // correct mask
                operand.mask = MatchMaskToInputOutput(operand.mask, input.mask, true);

                if (shader.shaderFunctionType == UShaderFunctionType.Fragment && input.type == "SV_IsFrontFace")
                {
                    operand.metadataName = input.name;
                }
                else
                {
                    operand.metadataName = shader.shaderFunctionType switch
                    {
                        UShaderFunctionType.Vertex => $"{USILConstants.VERT_INPUT_NAME}.{input.name}",
                        UShaderFunctionType.Fragment => $"{USILConstants.FRAG_INPUT_NAME}.{input.name}",
                        _ => $"unk_input.{input.name}",
                    };
                }

                operand.metadataNameAssigned = true;
            }
            else if (operand.operandType == USILOperandType.OutputRegister)
            {
                int searchMask = 0;
                for (int i = 0; i < operand.mask.Length; i++)
                {
                    searchMask |= 1 << operand.mask[i];
                }

                List<USILInputOutput> outputs = shader.outputs.Where(
                    o => o.register == operand.registerIndex && (searchMask & o.mask) != 0
                ).ToList();

                foreach (USILInputOutput output in outputs)
                {
                    // correct mask
                    int[] matchedMask = MatchMaskToInputOutput(operand.mask, output.mask, true);
                    int[] realMatchedMask = MatchMaskToInputOutput(operand.mask, output.mask, false);
                    operand.mask = matchedMask;

                    operand.metadataName = shader.shaderFunctionType switch
                    {
                        UShaderFunctionType.Vertex => $"{USILConstants.VERT_OUTPUT_LOCAL_NAME}.{output.name}",
                        UShaderFunctionType.Fragment => $"{USILConstants.FRAG_OUTPUT_LOCAL_NAME}.{output.name}",
                        _ => $"unk_output.{output.name}",
                    };
                    operand.metadataNameAssigned = true;
                }
            }
            else if (DXShaderNamingUtils.HasSpecialInputOutputName(operand.operandType))
            {
                string name = DXShaderNamingUtils.GetSpecialInputOutputName(operand.operandType);

                operand.metadataName = shader.shaderFunctionType switch
                {
                    UShaderFunctionType.Vertex => $"{USILConstants.VERT_OUTPUT_LOCAL_NAME}.{name}",
                    UShaderFunctionType.Fragment => $"{USILConstants.FRAG_OUTPUT_LOCAL_NAME}.{name}",
                    _ => $"unk_special.{name}",
                };
                operand.metadataNameAssigned = true;
            }
        }

        // DX packs several small interpolators into one output register (o1.x = TEXCOORD0,
        // o1.y = TEXCOORD1, ...). A write covering more than one of them must become one write per
        // signature element; otherwise the operand gets a single name and the other outputs are never
        // written. Only component-wise instructions are split: every source must line up with the
        // destination mask one-to-one (or be a scalar), as the DX-to-USIL pass maps them.
        private static void SplitPackedOutputWrites(UShaderProgram shader)
        {
            List<USILInstruction> result = new List<USILInstruction>(shader.instructions.Count);
            foreach (USILInstruction inst in shader.instructions)
            {
                USILOperand? dest = inst.destOperand;
                if (dest == null || dest.operandType != USILOperandType.OutputRegister || dest.mask.Length < 2)
                {
                    result.Add(inst);
                    continue;
                }

                int destBits = 0;
                foreach (int c in dest.mask)
                {
                    destBits |= 1 << c;
                }
                List<USILInputOutput> outputs = shader.outputs
                    .Where(o => o.register == dest.registerIndex && (destBits & o.mask) != 0)
                    .ToList();
                bool aligned = inst.srcOperands.All(s => SrcWidth(s) == dest.mask.Length || SrcWidth(s) == 1);
                if (outputs.Count < 2 || !aligned)
                {
                    if (outputs.Count >= 2)
                    {
                        Console.WriteLine($"packed output write left unsplit: {inst}");
                    }
                    result.Add(inst);
                    continue;
                }

                foreach (USILInputOutput output in outputs)
                {
                    List<int> positions = new List<int>();
                    for (int i = 0; i < dest.mask.Length; i++)
                    {
                        if (((1 << dest.mask[i]) & output.mask) != 0)
                        {
                            positions.Add(i);
                        }
                    }

                    USILInstruction part = new USILInstruction
                    {
                        instructionType = inst.instructionType,
                        saturate = inst.saturate,
                        commented = inst.commented,
                        isIntVariant = inst.isIntVariant,
                        isIntUnsigned = inst.isIntUnsigned,
                        destOperand = Slice(dest, positions, dest.mask.Length),
                    };
                    foreach (USILOperand src in inst.srcOperands)
                    {
                        part.srcOperands.Add(Slice(src, positions, dest.mask.Length));
                    }
                    result.Add(part);
                }
            }
            shader.instructions.Clear();
            shader.instructions.AddRange(result);
        }

        // The read side of packed interpolators: v1.xyz can be TEXCOORD0.x, TEXCOORD1.x and
        // TEXCOORD2.x. Naming the whole operand after the first element read the same value three
        // times. A read spanning several elements becomes floatN(inp.a.x, inp.b.x, ...).
        private static bool SplitPackedInputRead(USILOperand operand, UShaderProgram shader)
        {
            if (operand.mask.Length < 2)
            {
                return false;
            }
            List<USILInputOutput> owners = new List<USILInputOutput>();
            foreach (int c in operand.mask)
            {
                USILInputOutput? owner = shader.inputs.FirstOrDefault(i => i.register == operand.registerIndex && ((1 << c) & i.mask) != 0);
                if (owner == null)
                {
                    return false;
                }
                owners.Add(owner);
            }
            if (owners.Distinct().Count() < 2)
            {
                return false;
            }

            string prefix = shader.shaderFunctionType switch
            {
                UShaderFunctionType.Vertex => USILConstants.VERT_INPUT_NAME,
                UShaderFunctionType.Fragment => USILConstants.FRAG_INPUT_NAME,
                _ => "unk_input",
            };
            USILOperand[] children = new USILOperand[operand.mask.Length];
            for (int i = 0; i < operand.mask.Length; i++)
            {
                USILInputOutput owner = owners[i];
                children[i] = new USILOperand
                {
                    operandType = USILOperandType.InputRegister,
                    registerIndex = operand.registerIndex,
                    mask = MatchMaskToInputOutput(new[] { operand.mask[i] }, owner.mask, true),
                    displayMask = true,
                    metadataName = $"{prefix}.{owner.name}",
                    metadataNameAssigned = true,
                };
            }
            operand.operandType = USILOperandType.Multiple;
            operand.children = children;
            return true;
        }

        private static int SrcWidth(USILOperand op)
        {
            return op.operandType switch
            {
                USILOperandType.ImmediateFloat => op.immValueFloat.Length,
                USILOperandType.ImmediateInt => op.immValueInt.Length,
                _ => op.mask.Length,
            };
        }

        private static USILOperand Slice(USILOperand op, List<int> positions, int width)
        {
            USILOperand copy = new USILOperand(op);
            if (SrcWidth(op) != width)
            {
                return copy; // scalar: same value for every component
            }
            switch (op.operandType)
            {
                case USILOperandType.ImmediateFloat:
                    copy.immValueFloat = positions.Select(p => op.immValueFloat[p]).ToArray();
                    break;
                case USILOperandType.ImmediateInt:
                    copy.immValueInt = positions.Select(p => op.immValueInt[p]).ToArray();
                    break;
                default:
                    copy.mask = positions.Select(p => op.mask[p]).ToArray();
                    break;
            }
            return copy;
        }

        private static int[] MatchMaskToInputOutput(int[] mask, int maskTest, bool moveSwizzles)
        {
            // Move swizzles (for example, .zw -> .xy) based on first letter
            int moveCount = 0;
            int i;
            for (i = 0; i < 4; i++)
            {
                if ((maskTest & 1) == 1)
                {
                    break;
                }

                moveCount++;
                maskTest >>= 1;
            }

            // Count remaining 1 bits
            int bitCount = 0;
            for (; i < 4; i++)
            {
                if ((maskTest & 1) == 0)
                {
                    break;
                }

                bitCount++;
                maskTest >>= 1;
            }

            List<int> result = new List<int>();
            for (int j = 0; j < mask.Length; j++)
            {
                if (mask[j] >= moveCount && mask[j] < bitCount + moveCount)
                {
                    if (moveSwizzles)
                    {
                        result.Add(mask[j] - moveCount);
                    }
                    else
                    {
                        result.Add(mask[j]);
                    }
                }
            }
            return result.ToArray();
        }
    }
}
