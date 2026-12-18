gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES provider.cpp nano.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET gufo_nemochonk)
  get_filename_component(_nano_parent "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(NEMOCHONK_LLAMA_DIR "${_nano_parent}/llama.cpp" CACHE PATH
    "Path to fakerybakery/llama.cpp (nemochonk branch) source tree")
  set(NEMOCHONK_GGML_LIB_DIR "${_nano_parent}/hip/bin" CACHE PATH
    "Path to ROCm HIP build directory containing libggml.so, libggml-base.so, libllama.so, and libmtmd.so")

  if(NOT EXISTS "${NEMOCHONK_LLAMA_DIR}/ggml/include/ggml.h")
    message(FATAL_ERROR
      "NEMOCHONK_LLAMA_DIR='${NEMOCHONK_LLAMA_DIR}' does not contain ggml/include/ggml.h. "
      "Pass -DNEMOCHONK_LLAMA_DIR=/path/to/llama.cpp")
  endif()

  target_include_directories(gufo_nemochonk PRIVATE
    "${NEMOCHONK_LLAMA_DIR}/ggml/include"
    "${NEMOCHONK_LLAMA_DIR}/include"
    "${NEMOCHONK_LLAMA_DIR}/tools/mtmd")

  foreach(lib ggml ggml-base llama mtmd)
    set(_lib_path "${NEMOCHONK_GGML_LIB_DIR}/lib${lib}.so")
    if(NOT EXISTS "${_lib_path}")
      message(FATAL_ERROR
        "Missing ${_lib_path}. Build llama.cpp with -DGGML_HIP=ON -DBUILD_SHARED_LIBS=ON "
        "and pass -DNEMOCHONK_GGML_LIB_DIR=/path/to/hip/bin")
    endif()
    target_link_libraries(gufo_nemochonk PRIVATE "${_lib_path}")
  endforeach()
endif()

option(NEMOCHONK_HIP_MASK "Build the optional ROCm causal mask generator" OFF)
if(TARGET gufo_nemochonk AND NEMOCHONK_HIP_MASK)
  enable_language(HIP)
  target_sources(gufo_nemochonk PRIVATE "${CMAKE_CURRENT_LIST_DIR}/mask.hip")
  target_compile_definitions(gufo_nemochonk PRIVATE NANO_HIP_MASK)
  find_package(hip REQUIRED CONFIG)
  target_link_libraries(gufo_nemochonk PRIVATE hip::host)
endif()
