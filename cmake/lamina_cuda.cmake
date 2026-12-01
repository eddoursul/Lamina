# The CUDA toolkit of the build: the versions Lamina refuses, and nvcc found where the toolkit's installers put it.
# The engine's build (CMakeLists.txt) takes it before enable_language(CUDA).
#
#   lamina_cuda_refusal(<version> <newest> <var>)   <var>: why CUDA <version> (nvcc's V number) cannot build for GPUs
#                                                   up to compute capability <newest> (120: 12.0), empty when it can
#   lamina_find_nvcc(<newest>)                      CMAKE_CUDA_COMPILER (cached): the first nvcc lamina_cuda_refusal
#                                                   takes, of the PATH's, CUDA_PATH's, CUDAToolkit_ROOT's and the
#                                                   installers' folders (NVIDIA's on Windows, /usr/local/cuda*,
#                                                   /opt/cuda; the newest version first); stops the configure, saying
#                                                   what it found, when none

function(lamina_cuda_refusal version newest var)
  set(_why "")
  if(version VERSION_LESS 13.0)   # #220, #224: crashes in long prompts on RTX 50 GPUs with 12.8
    set(_why "Lamina builds with the CUDA toolkit 13.0 or newer.")
  # upstream #892, #968: 13.2.0's and 13.2.1's nvcc (builds below V13.2.86) made garbage answers on RTX 50 GPUs
  elseif(newest GREATER_EQUAL 120 AND version VERSION_GREATER_EQUAL 13.2 AND version VERSION_LESS 13.2.86)
    string(CONCAT _why "CUDA 13.2.0 and 13.2.1 compile some of the engine's kernels wrong for RTX 50 GPUs (sm_120): "
                       "their answers are garbage. Use CUDA 13.0, 13.1 or 13.2.2 and newer, or build for older GPUs only.")
  endif()
  set(${var} "${_why}" PARENT_SCOPE)
endfunction()

function(lamina_find_nvcc newest)
  cmake_path(CONVERT "$ENV{PATH}" TO_CMAKE_PATH_LIST _dirs NORMALIZE)
  foreach(_root IN ITEMS "$ENV{CUDA_PATH}" "${CUDAToolkit_ROOT}" "$ENV{CUDAToolkit_ROOT}")
    if(NOT _root STREQUAL "")
      file(TO_CMAKE_PATH "${_root}/bin" _bin)
      list(APPEND _dirs "${_bin}")
    endif()
  endforeach()
  if(WIN32)
    file(TO_CMAKE_PATH "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA" _where)
    file(GLOB _kits LIST_DIRECTORIES true "${_where}/v*")
    set(_last "")
  else()
    set(_where "/usr/local/cuda*, /opt/cuda")
    list(APPEND _dirs /usr/local/cuda/bin)
    file(GLOB _kits LIST_DIRECTORIES true /usr/local/cuda-*)
    set(_last /opt/cuda/bin)
  endif()
  list(SORT _kits COMPARE NATURAL ORDER DESCENDING)
  list(TRANSFORM _kits APPEND /bin)
  list(APPEND _dirs ${_kits} ${_last})

  set(_seen "")
  foreach(_dir IN LISTS _dirs)
    set(_nvcc "${_dir}/nvcc${CMAKE_EXECUTABLE_SUFFIX}")
    if(NOT EXISTS "${_nvcc}" OR IS_DIRECTORY "${_nvcc}")
      continue()
    endif()
    file(REAL_PATH "${_nvcc}" _real)   # a folder named twice, /usr/local/cuda's link: one look
    if(_real IN_LIST _seen)
      continue()
    endif()
    list(APPEND _seen "${_real}")
    execute_process(COMMAND "${_nvcc}" --version OUTPUT_VARIABLE _out ERROR_QUIET)
    if(NOT _out MATCHES "V([0-9]+\\.[0-9]+\\.[0-9]+)")
      message(STATUS "Lamina: ${_nvcc} left out: nvcc --version names no version")
      continue()
    endif()
    set(_version "${CMAKE_MATCH_1}")
    lamina_cuda_refusal("${_version}" "${newest}" _why)
    if(_why STREQUAL "")
      set(CMAKE_CUDA_COMPILER "${_nvcc}" CACHE FILEPATH "the CUDA compiler" FORCE)   # over a failed configure's NOTFOUND
      return()
    endif()
    message(STATUS "Lamina: ${_nvcc} left out: CUDA ${_version}. ${_why}")
  endforeach()

  if(_seen)
    set(_found "the nvcc found are left out (above)")
  else()
    set(_found "no nvcc on the PATH, in CUDA_PATH or CUDAToolkit_ROOT, or in ${_where}")
  endif()
  message(FATAL_ERROR "No CUDA toolkit to build with: ${_found}. Install the CUDA toolkit 13.0 or newer "
                      "(https://developer.nvidia.com/cuda-downloads), or name its nvcc with CUDACXX or "
                      "-DCMAKE_CUDA_COMPILER.")
endfunction()
