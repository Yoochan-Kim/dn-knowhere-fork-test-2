#!/bin/bash
find ../ ../impl ../test -regextype posix-extended -regex '.*\.(cpp|hpp|c|h)' -exec clang-format -style=file -i {} +