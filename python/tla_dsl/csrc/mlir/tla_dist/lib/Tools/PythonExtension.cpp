// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Passes/PipelineExtension.h"
#include "Tools/TlaDistCompilePipeline.h"
#include "mlir-c/Bindings/Python/Interop.h"
#include "mlir/CAPI/IR.h"

static PyObject* loadDistDialect(PyObject*, PyObject* context)
{
    PyObject* capsule = PyObject_GetAttrString(context, MLIR_PYTHON_CAPI_PTR_ATTR);
    if (!capsule)
        return nullptr;
    MlirContext ctx = mlirPythonCapsuleToContext(capsule);
    Py_DECREF(capsule);
    if (mlirContextIsNull(ctx))
        return nullptr;
    tla_dist::loadDistDialect(*unwrap(ctx));
    Py_RETURN_NONE;
}

static PyObject* containsCommunication(PyObject*, PyObject* module)
{
    PyObject* capsule = PyObject_GetAttrString(module, MLIR_PYTHON_CAPI_PTR_ATTR);
    if (!capsule)
        return nullptr;
    MlirModule mod = mlirPythonCapsuleToModule(capsule);
    Py_DECREF(capsule);
    if (mlirModuleIsNull(mod))
        return nullptr;
    return PyBool_FromLong(tla_dist::containsCommunication(unwrap(mod)));
}

static PyMethodDef methods[] = {
    {"contains_communication", containsCommunication, METH_O,
     "Check the specialized module for communication operations."},
    {"load_dist_dialect", loadDistDialect, METH_O, "Load TlaDistDialect into the given MLIR context."},
    {nullptr, nullptr, 0, nullptr},
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_pipeline", nullptr, -1, methods};

PyMODINIT_FUNC PyInit__pipeline()
{
    PyObject* result = PyModule_Create(&module);
    if (!result)
        return nullptr;
    PyObject* capsule = PyCapsule_New(
        const_cast<tla::PipelineExtension*>(&tla_dist::pipelineExtension()), tla::pipelineExtensionCapsule, nullptr);
    if (!capsule || PyModule_AddObject(result, "extension", capsule) < 0) {
        Py_XDECREF(capsule);
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
