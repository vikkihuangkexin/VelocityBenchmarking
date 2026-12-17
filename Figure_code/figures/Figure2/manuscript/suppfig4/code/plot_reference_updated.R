#!/usr/bin/env Rscript
# Adapted from reference/ original_reference_plot.R. Rank computation is separate.
suppressPackageStartupMessages({library(ComplexHeatmap); library(circlize); library(grid)})
args <- commandArgs(trailingOnly=TRUE)
root <- if (length(args)) normalizePath(args[1]) else normalizePath('.')
read_matrix <- function(name) {
  d <- read.csv(file.path(root,'tables',name),check.names=FALSE,row.names=1)
  t(as.matrix(d))
}
main <- read_matrix('main26_rank_matrix.csv')
pair <- read_matrix('paired_real_rank_matrix.csv')
stopifnot(identical(rownames(main),rownames(pair)), ncol(main)==26, ncol(pair)==2)
stopifnot(all(is.na(pair[4:6,,drop=FALSE])))
pal <- read.csv(file.path(root,'inputs/reference_palette.csv'))
make <- function(mat, vmax, nm, title, row_labels) {
  ticks <- if(vmax==2) c(1,2) else c(1,10,20,26)
  Heatmap(mat, name=nm,
    col=colorRamp2(1+pal$position*(vmax-1),pal$hex,space='RGB'),na_col='#D9D9D9',
    cluster_rows=FALSE,cluster_columns=FALSE,
    row_order=seq_len(nrow(mat)),column_order=seq_len(ncol(mat)),
    show_row_names=row_labels,row_names_side='left',
    row_names_gp=gpar(fontsize=9,col='black'),row_names_max_width=unit(2.5,'in'),
    column_names_side='bottom',column_names_rot=90,
    column_names_gp=gpar(fontsize=9,col='black'),column_names_max_height=unit(1.5,'in'),
    rect_gp=gpar(col='white',lwd=1),border=FALSE,
    width=unit(0.34*ncol(mat),'in'),height=unit(0.34*nrow(mat),'in'),
    column_title=title,column_title_gp=gpar(fontsize=9),
    heatmap_legend_param=list(title=paste0('Rank (',vmax,')'),at=ticks,
      labels=as.character(ticks),title_gp=gpar(fontsize=8),labels_gp=gpar(fontsize=8),
      legend_height=unit(0.9,'in')))
}
make_all <- function() make(main,26,'main_rank','26 methods',TRUE) +
  make(pair,2,'pair_rank','Shared real',FALSE)
out <- file.path(root,'figures');dir.create(out,showWarnings=FALSE)
render <- function() {
  drawn<-draw(make_all(),ht_gap=unit(5,'mm'),heatmap_legend_side='right',padding=unit(rep(4,4),'mm'))
  grid.text('TSvelo / RegVelo: independent ranks on shared real datasets; simulation excluded.',
            x=0.52,y=unit(2,'mm'),gp=gpar(fontsize=8))
  # Actual ComplexHeatmap matrix, ordering and color mapping, not image-derived ranks.
  rows<-list()
  for(k in seq_along(drawn@ht_list)) {
    h<-drawn@ht_list[[k]]
    if(!inherits(h,"Heatmap")) next
    mat<-h@matrix
    for(i in seq_len(nrow(mat))) for(j in seq_len(ncol(mat))) {
      val<-mat[i,j]
      fill<-if(is.na(val)) "#D9D9D9" else h@matrix_color_mapping@col_fun(val)
      rows[[length(rows)+1L]]<-data.frame(population=if(k==1) "main26" else "paired_real",
        method=colnames(mat)[j],data_group=rownames(mat)[i],
        accuracy_rank=val,actual_fill=fill,row_index=i,column_index=j,
        scale_min=1,scale_max=if(k==1) 26 else 2,
        row_order_position=match(i,h@row_order),column_order_position=match(j,h@column_order))
    }
  }
  write.csv(do.call(rbind,rows),file.path(out,"Supplementary_Fig4_plotting.csv"),
            row.names=FALSE,na="NA")
}
prefix <- file.path(out,'Supplementary_Fig4')
png(paste0(prefix,'.png'),width=14,height=4.5,units='in',res=300,bg='white',type='cairo-png');render();dev.off()
writeBin(png::writePNG(png::readPNG(paste0(prefix,'.png'),native=TRUE),
  target=raw(),dpi=300),paste0(prefix,'.png'))
cairo_pdf(paste0(prefix,'.pdf'),width=14,height=4.5,bg='white');render();dev.off()
svglite::svglite(paste0(prefix,'.svg'),width=14,height=4.5,bg='white');render();dev.off()
writeLines(capture.output(sessionInfo()),file.path(out,'R_sessionInfo.txt'))
writeLines('{"renderer":"R ComplexHeatmap","palette":"inputs/reference_palette.csv"}',file.path(out,'renderer.json'))
