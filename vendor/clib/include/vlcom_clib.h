// vlcom: included ahead of every file of the vendored C libraries (their build.rs). Their calls to
// the C library's inexact math functions, and to qsort, go to one implementation on every target
// (src/lib.rs, with the libm crate): system math libraries differ in the last bits, and qsort may
// order equal elements either way, so the command line and the browser build would otherwise write
// different files. sqrt, floor, ceil, fabs and round are exact everywhere and stay as they are.
#ifndef vlcom_CLIB_H_
#define vlcom_CLIB_H_

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

double vlcom_log(double x);
double vlcom_log2(double x);
double vlcom_log10(double x);
double vlcom_exp(double x);
double vlcom_pow(double x, double y);
float vlcom_logf(float x);
float vlcom_expf(float x);
double vlcom_exp2(double x);
double vlcom_log1p(double x);
double vlcom_tanh(double x);
double vlcom_cos(double x);
float vlcom_log1pf(float x);
void vlcom_qsort(void* base, size_t count, size_t size,
                   int (*compare)(const void*, const void*));

#define log vlcom_log
#define log2 vlcom_log2
#define log10 vlcom_log10
#define exp vlcom_exp
#define pow vlcom_pow
#define logf vlcom_logf
#define expf vlcom_expf
#define exp2 vlcom_exp2
#define log1p vlcom_log1p
#define tanh vlcom_tanh
#define cos vlcom_cos
#define log1pf vlcom_log1pf
#define qsort vlcom_qsort

#endif  // vlcom_CLIB_H_
