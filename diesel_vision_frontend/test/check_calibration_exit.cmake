# All cases terminate before opening a camera or writing calibration files.
function(check_cli expected diagnostic)
    execute_process(COMMAND "${PROGRAM}" ${ARGN}
        RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 5)
    if(NOT "${status}" STREQUAL "${expected}" OR NOT "${out}${err}" MATCHES "${diagnostic}")
        message(FATAL_ERROR "${ARGN}: expected ${expected} / ${diagnostic}, got ${status}: ${out}${err}")
    endif()
endfunction()

check_cli(0 "--cols" --help)
check_cli(2 "invalid number 12abc" --cols 12abc)
check_cli(2 "missing value for --rows" --rows)
check_cli(1 "--calibration" --measure-distance)
check_cli(2 "missing value for --out" --out --probe --help)
check_cli(2 "missing value for --images" --images -h --help)
