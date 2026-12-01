from pressure_layout import Study, parser

if __name__ == '__main__':
    args = parser('Compare covariance shortlisting with full-neighborhood search.').parse_args()
    Study(args.data,args.output).ablation_experiment()
