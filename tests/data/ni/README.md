# NI DIAdem test files

`test_sample0001`, `test_file_time` and `2021-02-26_07-55-01` (.tdm/.tdx) are
real TDM/TDX files from the test suite of tdm_loader 1.2.7
(https://pypi.org/project/tdm-loader/), used under its MIT licence:

> Copyright (c) 2012 Josh Ayers; Copyright (c) 2016 Florian Dobener
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> IN THE SOFTWARE.

`2021-02-26_07-55-01.tdm` is ZIP-compressed and has explicit, implicit_linear
and raw_linear channels in two groups; `test_file_time` has an eTimeUsi
timestamp channel; `test_sample0001` has int32 channels and unnamed channels.
