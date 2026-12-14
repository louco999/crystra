macro Out_X_Yobs_Ycalc_and_Difference(file)
{
  xdd_out file load out_record out_fmt out_eqn
  {
      " %11.6f  " = X;
      " %11.6f  " = Yobs;
      " %11.6f  " = Ycalc;
      " %11.6f\n" = Yobs-Ycalc;
  }
}